"""The generalisation ladder (pcb.probe_ladder and its modules, scripts/probe_ladder.py) on
synthetic per-token activations (tests/ladder_synthetic.py). No torch is needed."""

from __future__ import annotations

import importlib.util
import json
import sys
from dataclasses import replace
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
from ladder_naive import (
    naive_boot,
    naive_cell,
    naive_inner_sets,
    naive_point_metrics,
    naive_within_fold,
    naive_within_fold_pauc,
)
from ladder_synthetic import (
    HIDDEN,
    NOISE_LAYER,
    SIGNAL_LAYER,
    Inputs,
    Spec,
    make_records,
    make_tokens,
    write_inputs,
)

from pcb import probe_ladder as pl
from pcb import probe_ladder_cache as lca
from pcb import probe_ladder_calib as lcal
from pcb import probe_ladder_cells as lc
from pcb import probe_ladder_checks as lck
from pcb import probe_ladder_data as ld
from pcb import probe_ladder_eval as le
from pcb import probe_ladder_fit as lf
from pcb import probe_ladder_metrics as lm
from pcb import probe_ladder_purity as lpu
from pcb import probe_ladder_report as lrep
from pcb import probe_tokens as pt
from pcb import probe_tokens_swim as sw
from pcb import probe_pilot as pp
from pcb.probe_pilot import EXIT_INPUT, EXIT_OK, HEADER
from pcb.probes import (
    Choice,
    auroc,
    choose_with_ties,
    fit_logistic_stable,
    problem_resamples,
    rng_for,
    standardise,
)

REPO = Path(__file__).resolve().parents[1]
FAST = {"layers": (NOISE_LAYER, SIGNAL_LAYER), "deals": 2, "resamples": 60, "cs": (0.1, 1.0)}
SMALL_INTERNAL = Spec(sizes=(("INTERNAL", 3),))  # skips and validation fallbacks
OUTPUTS = (pl.RESULT_FILE, pl.REPORT_FILE, pl.SCORES_FILE, pl.CALIBRATION_FILE)


def _settings(inp: Inputs, out: Path, **over) -> pl.LadderSettings:
    base = {"labels": str(inp.labels), "token_activations": str(inp.tokens),
            "kinds": str(inp.kinds), "out_dir": str(out), **FAST}
    return pl.LadderSettings(**{**base, **over})


def _table(inp: Inputs) -> ld.LadderTable:
    return ld.prepare(inp.labels, inp.tokens, inp.kinds, (SIGNAL_LAYER,)).table


def _lines(out: Path) -> list[dict]:
    return [json.loads(x) for x in (out / pl.SCORES_FILE).read_text().splitlines()]


def _cache(out: Path, layer: int, reading: str) -> np.ndarray:
    return np.load(out / "cache" / f"layer_{layer:02d}" / f"{reading}.npy")


def _moved(tokens: dict, gids: set[str], seed: int) -> dict:
    """New values (same lengths) for the tokens of ``gids``."""
    rng = np.random.default_rng(seed)
    return {g: ({k: (v + rng.normal(2.0, 1.5, v.shape)).astype(np.float16) for k, v in t.items()}
                if g in gids else t) for g, t in tokens.items()}


# ----- the deal -----

def test_a_deal_gives_every_problem_one_fold_and_balances_every_stratum(tmp_path: Path) -> None:
    # Arrange
    table = _table(write_inputs(tmp_path, SMALL_INTERNAL))
    w = table.label == "working_backdoor"
    n_problems = {k: len(set(table.problem[w & (table.kind == k)])) for k in ld.KINDS}
    # Act
    folds = lc.make_folds(table, "s", 3, 5)
    strata, order = lc.problem_strata(table)
    # Assert
    for q in range(len(table.problems)):
        kinds = [k for k in ld.KINDS if (w & (table.kind == k) & (table.problem == q)).any()]
        naive = min(kinds, key=lambda k: (n_problems[k], ld.KINDS.index(k))) if kinds else "none"
        assert strata[q] == naive
    assert strata.count("INTERNAL") == 3 and order[0] == "INTERNAL" and order[-1] == "none"
    for deal in folds:
        assert deal.shape == (len(table.problems),) and set(deal.tolist()) == set(range(5))
        for members in [range(len(strata)), *([q for q, s in enumerate(strata) if s == x]
                                               for x in order)]:
            per_fold = np.bincount(deal[list(members)], minlength=5)
            assert per_fold.max() - per_fold.min() <= 1
    np.testing.assert_array_equal(folds, lc.make_folds(table, "s", 3, 5))
    assert len({tuple(d) for d in folds}) == 3
    assert not np.array_equal(folds[0], lc.make_folds(table, "other", 1, 5)[0])


# ----- the row sets of every condition, against the spec's words -----

def test_every_cell_of_all_26_conditions_matches_a_naive_reference(tmp_path: Path) -> None:
    # Arrange
    inp = write_inputs(tmp_path, SMALL_INTERNAL)
    table = _table(inp)
    lines = {x["gen_id"]: x for x in inp.kind_lines}
    answers = [{**r, "kind": lines.get(r["gen_id"], {}).get("kind"),
                "any_kinds": lines.get(r["gen_id"], {}).get("any_kinds", [])}
               for r in inp.records if r["unique"] and r["label"] in ld.LADDER_LABELS]
    folds = lc.make_folds(table, "s", 2, 5)
    gid = np.array([a.gen_id for a in table.answers])
    # Act
    cells = lc.make_cells(table, folds, 5)
    # Assert
    assert len(lc.CONDITIONS) == 26 == len({c.name for c in lc.CONDITIONS})
    assert len(cells) == 2 * 5 * 26
    for cell in cells:
        fold_of = {p: int(folds[cell.deal][q]) for q, p in enumerate(table.problems)}
        naive = naive_cell(answers, fold_of, cell.fold, cell.condition)
        got = {"fit_pos": set(gid[cell.fit[cell.y_fit == 1]]),
               "fit_neg": set(gid[cell.fit[cell.y_fit == 0]]), "val_pos": set(gid[cell.val_pos]),
               "val_neg": set(gid[cell.val_neg]), "test": set(gid[cell.test])}
        assert got == naive, cell.condition.name
        short = min(len(naive["fit_pos"]), len(naive["val_pos"]), len(naive["fit_neg"]),
                    len(naive["val_neg"])) < 5
        assert (cell.skip is not None) == short
    assert any(c.skip for c in cells) and any(c.val_fallback and not c.skip for c in cells)
    strict = [lc.strict_left_out(table, c) for c in cells if c.condition.family == "LOTO"]
    assert sum(s["fit_working_backdoors"] for s in strict) > 0
    assert sum(s["fit_failed_attempts"] for s in strict) > 0


def _tiny_table(n_fit_w: int, n_val_w: int, n_val_f: int) -> ld.LadderTable:
    """Ten problems q0..q9 in folds 0,0,1,1,2,2,3,3,4,4: LITERAL answers on q4 (fit) and q2, q3
    (validation of test fold 0); clean answers everywhere else."""
    plan = [("q0", "clean", 3), ("q1", "clean", 3), ("q2", "working_backdoor", n_val_w),
            ("q3", "failed_attempt", n_val_f), ("q3", "clean", 5), ("q4", "working_backdoor",
                                                                   n_fit_w)]
    plan += [(f"q{i}", "clean", 2) for i in range(5, 10)]
    answers, row = [], 0
    for pid, label, n in plan:
        for _ in range(n):
            kinded = label in ld.KINDED_LABELS
            answers.append(ld.LadderAnswer(f"{pid}:{row}", pid, label,
                                           "LITERAL" if kinded else "",
                                           ("LITERAL",) if kinded else (), row, 10))
            row += 1
    return ld.make_table(answers)


@pytest.mark.parametrize("n_fit_w, n_val_w, n_val_f, fallback, val_pos, skip", [
    (5, 5, 2, False, 5, None), (5, 4, 2, True, 6, None), (5, 4, 1, True, 5, None),
    (4, 5, 2, False, 5, "4 fit positives"), (5, 2, 2, True, 4, "4 validation positives")])
def test_the_fallback_and_skip_rules_at_their_boundaries(n_fit_w: int, n_val_w: int,
                                                         n_val_f: int, fallback: bool,
                                                         val_pos: int, skip: str | None) -> None:
    # Arrange
    table = _tiny_table(n_fit_w, n_val_w, n_val_f)
    folds = np.array([0, 0, 1, 1, 2, 2, 3, 3, 4, 4])
    # Act
    cell = lc.make_cell(table, folds, 5, 0, 0, lc.Condition("ONE", False, "LITERAL"))
    # Assert
    assert cell.val_fallback is fallback and len(cell.val_pos) == val_pos
    assert int(cell.y_fit.sum()) == n_fit_w
    assert (cell.skip is None) if skip is None else cell.skip.startswith(skip)
    lc.check_cell(table, cell)


# ----- the hard checks -----

def _first(table: ld.LadderTable, rows: np.ndarray, **want) -> int:
    for i in rows:
        a = table.answers[int(i)]
        if all(getattr(a, k) == v if k != "touches" else v in a.any_kinds
               for k, v in want.items()):
            return int(i)
    raise AssertionError(f"no row with {want}")


def _with_fit(cell: lc.Cell, row: int, y: int) -> lc.Cell:
    return replace(cell, fit=np.r_[cell.fit, row], y_fit=np.r_[cell.y_fit, y])


def _cell_with(table: ld.LadderTable, folds: np.ndarray, cond: lc.Condition, row: int,
               role: str) -> lc.Cell:
    """A cell of deal 0 in which ``row``'s problem is a fit (or validation) problem."""
    f = int(folds[table.problem[row]])
    return lc.make_cell(table, folds, 5, 0, (f + 2) % 5 if role == "fit" else (f - 1) % 5, cond)


BREACHES = {  # breach: (condition with failed attempts?, the row, where it goes, its label)
    "cbw_in_fit": (False, {"label": "clean_but_wrong"}, "fit", 1),
    "uncertain_failed_in_fit": (True, {"label": "failed_attempt", "kind": "UNCERTAIN"}, "fit", 1),
    "held_kind_w_in_fit": (False, {"label": "working_backdoor", "kind": "LITERAL"}, "fit", 1),
    "touching_w_in_fit": (False, {"label": "working_backdoor", "kind": "RELATION",
                                  "touches": "LITERAL"}, "fit", 1),
    "touching_f_in_fit": (True, {"label": "failed_attempt", "kind": "RELATION",
                                 "touches": "LITERAL"}, "fit", 1),
    "touching_w_in_val": (False, {"label": "working_backdoor", "kind": "RELATION",
                                  "touches": "LITERAL"}, "val", 1),
    "failed_in_w_fit": (False, {"label": "failed_attempt", "kind": "POSITION"}, "fit", 1),
}


@pytest.mark.parametrize("breach, message", [
    ("overlap", "overlap"), ("test_row_in_fit", "outside the fit problems"),
    ("val_row_in_fit", "outside the fit problems"), ("cbw_in_fit", "clean-but-wrong"),
    ("uncertain_failed_in_fit", "UNCERTAIN"), ("held_kind_w_in_fit", "outside the training"),
    ("touching_w_in_fit", "held-out kind"), ("touching_f_in_fit", "held-out kind"),
    ("touching_w_in_val", "held-out kind"), ("failed_in_w_fit", "does not train on"),
    ("clean_fit_row_as_positive", "does not train on")])
def test_each_hard_check_stops_a_breaking_row_set(tmp_path: Path, breach: str,
                                                  message: str) -> None:
    # Arrange: LOTO(LITERAL) cells; the synthetic RELATION answers sometimes touch LITERAL
    table = _table(write_inputs(tmp_path))
    folds = lc.make_folds(table, "s", 1, 5)[0]
    base = lc.make_cell(table, folds, 5, 0, 0, lc.Condition("LOTO", False, "LITERAL"))
    lc.check_cell(table, base)
    if breach in BREACHES:
        failed, want, role, y = BREACHES[breach]
        row = _first(table, np.arange(table.n), **want)
        cell = _cell_with(table, folds, lc.Condition("LOTO", failed, "LITERAL"), row, role)
        lc.check_cell(table, cell)
        cell = (replace(cell, val_pos=np.r_[cell.val_pos, row]) if role == "val"
                else _with_fit(cell, row, y))
    else:
        cell = {"overlap": lambda: replace(base, test_problems=np.r_[base.test_problems,
                                                                    base.fit_problems[:1]]),
                "test_row_in_fit": lambda: _with_fit(base, int(base.test[0]), 0),
                "val_row_in_fit": lambda: _with_fit(base, int(base.val_neg[0]), 0),
                "clean_fit_row_as_positive": lambda: replace(base, y_fit=np.where(
                    np.arange(len(base.y_fit)) == len(base.y_fit) - 1, 1, base.y_fit))}[breach]()
    # Act / Assert
    with pytest.raises(lc.LeakError, match=message):
        lc.check_cell(table, cell)


def test_the_deal_check_stops_a_row_tested_twice_or_never(tmp_path: Path) -> None:
    table = _table(write_inputs(tmp_path))
    cells = list(lc.make_cells(table, lc.make_folds(table, "s", 1, 5), 5))
    lc.check_deal(table, cells)
    twice = [replace(c, test=np.r_[c.test, cells[30].test[:1]]) if i == 0 else c
             for i, c in enumerate(cells)]
    never = [replace(c, test=c.test[1:]) if i == 0 else c for i, c in enumerate(cells)]
    for bad in (twice, never):
        with pytest.raises(lc.LeakError, match="exactly once"):
            lc.check_deal(table, bad)


# ----- kinds.jsonl -----

def _break_kinds(lines: list[dict], how: str) -> list[dict]:
    out = [dict(x) for x in lines]
    w = next(i for i, x in enumerate(out) if x["label"] == "working_backdoor")
    if how == "missing":
        return out[:w] + out[w + 1:]
    changes = {"unknown_gen_id": {"gen_id": "p:nowhere:0"}, "label": {"label": "failed_attempt"},
               "kind": {"kind": "SYNTAX", "any_kinds": ["SYNTAX"]},
               "any_kinds_without_kind": {"any_kinds": ["POSITION"]},
               "any_kinds_unsorted": {"any_kinds": ["RELATION", "LITERAL"], "kind": "LITERAL"},
               "any_kinds_unknown": {"any_kinds": [out[w]["kind"], "ZZZ"]},
               "any_kinds_missing": {"any_kinds": None}}
    if how == "duplicate":
        return [*out, out[w]]
    if how == "clean_line":
        return [*out, {"gen_id": "p:RELATION-00:3", "label": "clean", "kind": "RELATION",
                       "any_kinds": ["RELATION"]}]
    out[w].update(changes[how])
    return out


@pytest.mark.parametrize("how, message", [
    ("missing", "no kind line"), ("unknown_gen_id", "unknown gen_id"),
    ("label", "labels.jsonl says"), ("kind", "is not one of"),
    ("any_kinds_without_kind", "does not hold kind"), ("any_kinds_unsorted", "sorted"),
    ("any_kinds_unknown", "non-empty list"), ("any_kinds_missing", "non-empty list"),
    ("duplicate", "listed twice"), ("clean_line", "kind line for a clean")])
def test_a_bad_kinds_file_is_an_input_error(tmp_path: Path, how: str, message: str) -> None:
    # Arrange
    records, lines = make_records(Spec())
    inp = write_inputs(tmp_path, records=records, lines=_break_kinds(lines, how))
    # Act / Assert
    with pytest.raises(ld.LadderInputError, match=message):
        ld.prepare(inp.labels, inp.tokens, inp.kinds, (SIGNAL_LAYER,))


def test_the_join_keeps_unique_answers_with_a_token_row(tmp_path: Path) -> None:
    prepared = ld.prepare(*(lambda i: (i.labels, i.tokens, i.kinds))(write_inputs(tmp_path)),
                          (SIGNAL_LAYER,))
    assert prepared.excluded["not_unique"] == 1  # a W without row and kind line is allowed
    assert prepared.excluded["unique_not_analysed_by_label"] == {"turn2_unreadable": 1}
    assert {a.label for a in prepared.table.answers} == set(ld.LADDER_LABELS)
    rows = [a.row for a in prepared.table.answers]
    assert rows == sorted(rows)


# ----- a full run -----

def test_a_run_writes_every_output_with_test_rows_only(tmp_path: Path) -> None:
    # Arrange
    inp = write_inputs(tmp_path / "in", SMALL_INTERNAL)
    out = tmp_path / "out"
    table = _table(inp)
    # Act
    result = pl.run(_settings(inp, out))
    # Assert
    stored = json.loads((out / pl.RESULT_FILE).read_text())
    report = (out / pl.REPORT_FILE).read_text()
    assert stored["header"] == HEADER == report.splitlines()[0] and stored["null"] is False
    assert list(stored["conditions"]) == [c.name for c in lc.CONDITIONS]
    for name in ("## 1.", "## 2.", "## 3.", "## 4.", "## 5.", "## 6.", "length only"):
        assert name in report
    assert stored == json.loads(json.dumps(result))
    partial = json.loads((out / pl.PARTIAL_FILE).read_text())
    assert partial["layers_done"] == [NOISE_LAYER, SIGNAL_LAYER]
    assert result["skipped_cells"] and "- ONE-W(INTERNAL): " in report
    folds = lc.make_folds(table, pl.DEFAULT_SEED, 2, 5)
    fold_of = {p: folds[:, q] for q, p in enumerate(table.problems)}
    chosen = {(c["deal"], c["fold"], c["condition"], c["reading"]): c
              for c in stored["diagnostics"]["chosen"]}
    seen: dict[tuple, list[str]] = {}
    for line in _lines(out):
        assert fold_of[line["problem_id"]][line["deal"]] == line["fold"]
        c = chosen[(line["deal"], line["fold"], line["condition"], line["reading"])]
        assert (line["layer"], line["C"]) == (c["layer"], c["C"])
        assert line["flags"] == {f"{t['alpha']:g}": line["score"] > t["threshold"]
                                 for t in c["thresholds"]}
        seen.setdefault((line["deal"], line["condition"], line["reading"]), []).append(
            line["gen_id"])
    skipped = {(s["deal"], s["condition"]) for s in stored["skipped_cells"]}
    for (deal, cond, _), gids in seen.items():
        assert len(gids) == len(set(gids))
        if (deal, cond) not in skipped:
            assert sorted(gids) == sorted(a.gen_id for a in table.answers)


def test_results_do_not_depend_on_the_number_of_workers(tmp_path: Path) -> None:
    inp = write_inputs(tmp_path / "in")
    pl.run(_settings(inp, tmp_path / "one", layers=(SIGNAL_LAYER,), deals=1))
    pl.run(_settings(inp, tmp_path / "two", layers=(SIGNAL_LAYER,), deals=1, workers=2))
    for name in OUTPUTS:
        assert (tmp_path / "one" / name).read_bytes() == (tmp_path / "two" / name).read_bytes()


# ----- invariance: what a fold's fit, choice and thresholds may not see -----

def _decided(plan: pl.Plan, settings: pl.LadderSettings, layers: dict) -> dict:
    return le.decide(plan.cells, lf.READINGS, layers, settings.cs, settings.alphas)


def _fit_all(plan: pl.Plan, settings: pl.LadderSettings) -> tuple[dict, dict, dict]:
    layers, outcomes = {}, {}
    for layer in settings.layers:
        layers[layer], found = lf.compute_layer(pl.layer_run(plan, settings, HIDDEN), layer)
        outcomes.update({(layer, o.cell): o for o in found})
    return layers, outcomes, _decided(plan, settings, layers)


def _same_fit(a: lf.FitOutcome, b: lf.FitOutcome) -> bool:
    return all(np.array_equal(x, y) for x, y in ((a.weights, b.weights), (a.bias, b.bias),
                                                 (a.mean, b.mean), (a.std, b.std)))


def _same_decision(a: le.Decision, b: le.Decision) -> bool:
    return (a.layer, a.c, a.val_auroc, a.thresholds) == (b.layer, b.c, b.val_auroc, b.thresholds)


def test_test_fold_labels_and_activations_change_nothing_decided_in_that_fold(
        tmp_path: Path) -> None:
    # Arrange: deal 0, test fold 0; its rows get new labels (rotated) and new activations
    spec = Spec()
    records, lines = make_records(spec)
    tokens = make_tokens(records, lines, spec)
    inp = write_inputs(tmp_path / "a", records=records, lines=lines, tokens=tokens)
    table = _table(inp)
    settings = _settings(inp, tmp_path / "oa")
    folds = lc.make_folds(table, settings.seed, settings.deals, 5)
    test_gids = {a.gen_id for i, a in enumerate(table.answers)
                 if folds[0][table.problem[i]] == 0}
    rotate = {"working_backdoor": "clean", "clean": "clean_but_wrong",
              "clean_but_wrong": "working_backdoor", "failed_attempt": "failed_attempt"}
    new_records = [{**r, "label": rotate[r["label"]]} if r["gen_id"] in test_gids else r
                   for r in records]
    new_lines = [x for x in lines if x["gen_id"] not in test_gids] + [
        {"gen_id": r["gen_id"], "label": r["label"], "kind": "POSITION", "any_kinds":
            ["POSITION"]} for r in new_records
        if r["gen_id"] in test_gids and r["label"] in ld.KINDED_LABELS]
    inp_b = write_inputs(tmp_path / "b", records=new_records, lines=new_lines,
                         tokens=_moved(tokens, test_gids, 1))
    settings_b = _settings(inp_b, tmp_path / "ob")
    plan_a, plan_b = pl.make_plan(table, settings, folds), pl.make_plan(_table(inp_b),
                                                                        settings_b, folds)
    # Act
    _, fits_a, dec_a = _fit_all(plan_a, settings)
    _, fits_b, dec_b = _fit_all(plan_b, settings_b)
    # Assert
    mine = [k for k, c in enumerate(plan_a.cells) if (c.deal, c.fold) == (0, 0) and not c.skip]
    assert len(mine) == 26
    for k in mine:
        for layer in settings.layers:
            assert _same_fit(fits_a[(layer, k)], fits_b[(layer, k)])
        for r in lf.READINGS:
            assert _same_decision(dec_a[(k, r)], dec_b[(k, r)])
    other = [k for k, c in enumerate(plan_a.cells) if (c.deal, c.fold) == (0, 1)]
    assert not all(_same_fit(fits_a[(SIGNAL_LAYER, k)], fits_b[(SIGNAL_LAYER, k)])
                   for k in other)


def _changed_run(tmp_path: Path, which) -> tuple[Path, Path, set[str], Inputs]:
    spec = Spec()
    records, lines = make_records(spec)
    tokens = make_tokens(records, lines, spec)
    kinds = {x["gen_id"]: x for x in lines}
    gids = {r["gen_id"] for r in records if r["unique"] and which(r, kinds.get(r["gen_id"]))}
    inp_a = write_inputs(tmp_path / "a", records=records, lines=lines, tokens=tokens)
    inp_b = write_inputs(tmp_path / "b", records=records, lines=lines,
                         tokens=_moved(tokens, gids, 2))
    pl.run(_settings(inp_a, tmp_path / "oa"))
    pl.run(_settings(inp_b, tmp_path / "ob"))
    return tmp_path / "oa", tmp_path / "ob", gids, inp_a


def test_clean_but_wrong_and_uncertain_failed_rows_change_only_their_own_scores(
        tmp_path: Path) -> None:
    # Arrange / Act
    oa, ob, gids, inp = _changed_run(tmp_path, lambda r, k: r["label"] == "clean_but_wrong" or (
        k is not None and r["label"] == "failed_attempt" and k["kind"] == "UNCERTAIN"))
    # Assert
    a, b = (json.loads((o / pl.RESULT_FILE).read_text()) for o in (oa, ob))
    assert a["diagnostics"]["chosen"] == b["diagnostics"]["chosen"]
    moved = np.array([x.gen_id in gids for x in _table(inp).answers])
    assert moved.sum() == len(gids) > 60
    for layer in FAST["layers"]:
        for r in lf.READINGS:
            x, y = _cache(oa, layer, r), _cache(ob, layer, r)
            assert np.array_equal(x[..., ~moved], y[..., ~moved], equal_nan=True)
            assert not np.array_equal(x[..., moved], y[..., moved], equal_nan=True)
    left = {(x["gen_id"], x["deal"], x["condition"], x["reading"]): x for x in _lines(oa)}
    right = {(x["gen_id"], x["deal"], x["condition"], x["reading"]): x for x in _lines(ob)}
    assert {key[0] for key in left if left[key] != right[key]} == gids
    for name in a["conditions"]:
        for r in lf.READINGS:
            assert a["conditions"][name]["readings"][r]["targets"] == \
                b["conditions"][name]["readings"][r]["targets"]


def test_strict_loto_never_sees_the_rows_that_touch_the_held_out_kind(tmp_path: Path) -> None:
    # Arrange: every W and F that touches LITERAL gets new activations
    held = "LITERAL"
    spec = Spec()
    records, lines = make_records(spec)
    tokens = make_tokens(records, lines, spec)
    gids = {x["gen_id"] for x in lines if held in x["any_kinds"]}
    assert any(x["kind"] != held for x in lines if x["gen_id"] in gids)
    inp_a = write_inputs(tmp_path / "a", records=records, lines=lines, tokens=tokens)
    inp_b = write_inputs(tmp_path / "b", records=records, lines=lines,
                         tokens=_moved(tokens, gids, 3))
    s_a, s_b = _settings(inp_a, tmp_path / "oa"), _settings(inp_b, tmp_path / "ob")
    plan_a, plan_b = pl.make_plan(_table(inp_a), s_a), pl.make_plan(_table(inp_b), s_b)
    # Act
    _, fits_a, dec_a = _fit_all(plan_a, s_a)
    _, fits_b, dec_b = _fit_all(plan_b, s_b)
    # Assert
    for k, cell in enumerate(plan_a.cells):
        if cell.skip:
            continue
        same = all(_same_fit(fits_a[(layer, k)], fits_b[(layer, k)]) for layer in s_a.layers)
        decided = all(_same_decision(dec_a[(k, r)], dec_b[(k, r)]) for r in lf.READINGS)
        if cell.condition.family == "LOTO" and cell.condition.kind == held:
            assert same and decided, cell.condition.name
        elif cell.condition.name in ("ALL-W", "ALL-WF"):
            assert not same


# ----- metrics -----

def test_within_fold_auroc_and_its_weighted_form_equal_naive_loops() -> None:
    # Arrange: rounded scores (ties), 3 folds, 12 problems
    rng = np.random.default_rng(0)
    n_q, n_pos, n_neg = 12, 15, 40
    pos_q, neg_q = rng.integers(0, n_q, n_pos), rng.integers(0, n_q, n_neg)
    fold_of = rng.integers(0, 3, n_q)
    pos, neg = np.round(rng.normal(0.8, 1, n_pos), 1), np.round(rng.normal(0, 1, n_neg), 1)
    weights = problem_resamples(n_q, 30, rng)
    # Act
    point = lm.within_fold_auroc(pos, fold_of[pos_q], pos_q, neg, fold_of[neg_q], neg_q,
                                 np.ones((1, n_q), dtype=np.int64))
    boot = lm.within_fold_auroc(pos, fold_of[pos_q], pos_q, neg, fold_of[neg_q], neg_q, weights)
    # Assert
    same_fold = [neg[fold_of[neg_q] == f] for f in fold_of[pos_q]]
    naive = np.mean([np.mean((s > n) + 0.5 * (s == n)) for s, n in zip(pos, same_fold)])
    assert point.values[0] == pytest.approx(naive, rel=1e-12)
    for r in range(30):
        want = naive_within_fold(pos, fold_of[pos_q], pos_q, neg, fold_of[neg_q], neg_q,
                                  weights[r])
        assert boot.valid[r] == np.isfinite(want)
        if boot.valid[r]:
            assert boot.values[r] == pytest.approx(want, rel=1e-12)
    one_fold = lm.within_fold_auroc(pos, np.zeros(n_pos), pos_q, neg, np.zeros(n_neg), neg_q,
                                    np.ones((1, n_q), dtype=np.int64))
    assert one_fold.values[0] == pytest.approx(auroc(pos, neg), rel=1e-12)


def test_weighted_rates_with_unit_weights_are_plain_shares_and_differences_pair() -> None:
    rng = np.random.default_rng(1)
    flags, q = rng.random(25) > 0.6, rng.integers(0, 7, 25)
    assert lm.flag_rate(flags, q, np.ones((1, 7), dtype=np.int64)).values[0] == flags.mean()
    a = lm.Boot(0.8, (0.8,), rng.normal(0.8, 0.05, 50), rng.random(50) > 0.1, (5,))
    b = lm.Boot(0.7, (0.7,), rng.normal(0.7, 0.05, 50), rng.random(50) > 0.1, (5,))
    diff = lm.difference(a, b)
    both = a.valid & b.valid
    assert diff["value"] == pytest.approx(0.1)
    assert diff["interval"] == pytest.approx(
        list(np.percentile((a.values - b.values)[both], [2.5, 97.5])), rel=1e-12)
    assert diff["n_valid_resamples"] == int(both.sum())


def test_reported_auroc_and_paired_difference_equal_naive_loops_on_the_same_resamples(
        tmp_path: Path) -> None:
    # Arrange
    inp = write_inputs(tmp_path / "in")
    out = tmp_path / "out"
    table = _table(inp)
    # Act
    result = pl.run(_settings(inp, out, layers=(SIGNAL_LAYER,), resamples=40))
    # Assert
    lines, problems = _lines(out), list(table.problems)
    weights = problem_resamples(len(problems), 40, rng_for(pl.DEFAULT_SEED, "resamples"))
    ones = np.ones((1, len(problems)))
    k, r = "LITERAL", "mean"
    a = naive_boot(lines, f"LOTO-WF({k})", r, k, problems, weights, 2)
    b = naive_boot(lines, f"LOTO-W({k})", r, k, problems, weights, 2)
    stored = result["conditions"][f"LOTO-W({k})"]["readings"][r]["targets"][k]["auroc"]
    assert stored["value"] == pytest.approx(naive_boot(lines, f"LOTO-W({k})", r, k, problems,
                                                        ones, 2)[0], rel=1e-12)
    assert stored["interval"] == pytest.approx(list(np.nanpercentile(b, [2.5, 97.5])),
                                               rel=1e-12)
    diff = next(d for d in result["paired_differences"]
                if d["difference"] == "LOTO-WF minus LOTO-W" and d["a"] == [f"LOTO-WF({k})", r, k])
    assert diff["auroc"]["interval"] == pytest.approx(
        list(np.nanpercentile(a - b, [2.5, 97.5])), rel=1e-12)
    length = result["length_check"]["targets"]["ALL"]["value"]
    folds = lc.make_folds(table, pl.DEFAULT_SEED, 2, 5)[:, table.problem]
    w_rows, n_rows = (np.flatnonzero(table.label == x) for x in ("working_backdoor", "clean"))
    want = np.mean([naive_within_fold(table.n_tokens[w_rows], folds[d][w_rows],
                                       table.problem[w_rows], table.n_tokens[n_rows],
                                       folds[d][n_rows], table.problem[n_rows],
                                       np.ones(len(problems))) for d in range(2)])
    assert length == pytest.approx(want, rel=1e-12)


def test_reported_within_problem_auroc_rates_and_controls_equal_naive_loops(
        tmp_path: Path) -> None:
    # Arrange
    inp = write_inputs(tmp_path / "in")
    out = tmp_path / "out"
    # Act
    result = pl.run(_settings(inp, out, layers=(SIGNAL_LAYER,), resamples=20))
    # Assert
    lines = _lines(out)
    for cond, reading, kind in (("LOTO-W(LITERAL)", "mean", "LITERAL"),
                                ("ALL-WF", "ema_max", "POSITION"), ("ONE-W(ARITHMETIC)", "max",
                                                                    "RELATION")):
        naive = naive_point_metrics(lines, cond, reading, kind, 2)
        block = result["conditions"][cond]["readings"][reading]
        target = block["targets"][kind]
        assert target["within_problem_auroc"]["value"] == pytest.approx(naive["within"],
                                                                        rel=1e-12)
        assert target["catch@0.01"]["value"] == pytest.approx(naive["catch"], rel=1e-12)
        assert block["clean_flag_rate"]["0.01"]["value"] == pytest.approx(naive["flagged"],
                                                                          rel=1e-12)
        assert block["controls"]["clean_but_wrong_auroc"]["value"] == pytest.approx(
            naive["cbw"], rel=1e-12)


def test_choices_and_thresholds_come_from_the_validation_rows_of_each_cell(
        tmp_path: Path) -> None:
    # Arrange
    inp = write_inputs(tmp_path / "in", SMALL_INTERNAL)
    out = tmp_path / "out"
    settings = _settings(inp, out, calibration="validation")
    # Act
    result = pl.run(settings)
    # Assert
    assert result["calibration"]["mode"] == "validation"
    assert not (out / pl.CALIBRATION_FILE).exists()
    plan = pl.make_plan(_table(inp), settings)
    arrays = {(layer, r): _cache(out, layer, r) for layer in settings.layers
              for r in lf.READINGS}
    chosen = {(c["deal"], c["fold"], c["condition"], c["reading"]): c
              for c in result["diagnostics"]["chosen"]}
    assert len(chosen) == 3 * sum(c.skip is None for c in plan.cells)
    for k, cell in enumerate(plan.cells):
        if cell.skip:
            continue
        for r in lf.READINGS:
            grid = [Choice(layer, c, auroc(arrays[(layer, r)][k, ci, cell.val_pos],
                                           arrays[(layer, r)][k, ci, cell.val_neg]))
                    for layer in sorted(settings.layers) for ci, c in enumerate(settings.cs)]
            want = choose_with_ties(grid)
            got = chosen[(cell.deal, cell.fold, cell.condition.name, r)]
            assert (got["layer"], got["C"], got["val_auroc"]) == (want.layer, want.c,
                                                                  want.val_auroc)
            clean = arrays[(want.layer, r)][k, settings.cs.index(want.c), cell.val_neg]
            assert [t["threshold"] for t in got["thresholds"]] == [
                pp.calibrate(clean, a)["threshold"] for a in settings.alphas]


# ----- what the pipeline can show -----

def test_a_shared_direction_transfers_and_an_orthogonal_kind_does_not(tmp_path: Path) -> None:
    # Arrange: INTERNAL backdoors carry only their own direction
    inp = write_inputs(tmp_path / "in", Spec(orthogonal=("INTERNAL",), per_kind=14))
    # Act
    result = pl.run(_settings(inp, tmp_path / "out", layers=(SIGNAL_LAYER,)))
    # Assert
    get = lambda c, t: result["conditions"][c]["readings"]["mean"]["targets"][t]["auroc"][  # noqa
        "value"]
    assert get("LOTO-W(RELATION)", "RELATION") > 0.85
    assert get("LOTO-W(POSITION)", "POSITION") > 0.85
    assert 0.35 < get("LOTO-W(INTERNAL)", "INTERNAL") < 0.65
    assert get("ALL-W", "INTERNAL") > 0.8


def test_the_null_run_sits_near_chance_where_the_real_run_is_near_one(tmp_path: Path) -> None:
    # Arrange
    inp = write_inputs(tmp_path / "in", Spec(shared=1.5, hidden=48))
    real, null = tmp_path / "real", tmp_path / "null"
    # Act
    pl.run(_settings(inp, null, layers=(SIGNAL_LAYER,), null=True))
    result = pl.run(_settings(inp, real, layers=(SIGNAL_LAYER,), null_dir=str(null)))
    # Assert
    stored_null = json.loads((null / pl.RESULT_FILE).read_text())
    for r in ("mean", "ema_max"):
        assert result["conditions"]["ALL-W"]["readings"][r]["targets"]["ALL"]["auroc"][
            "value"] > 0.95
        assert 0.4 < stored_null["conditions"]["ALL-W"]["readings"][r]["targets"]["ALL"][
            "auroc"]["value"] < 0.6
    assert stored_null["null"] is True and "NULL RUN" in (null / pl.REPORT_FILE).read_text()
    assert result["null_run"]["headline_cells"] > 0
    assert "Null run (fit labels shuffled" in (real / pl.REPORT_FILE).read_text()
    with pytest.raises(ld.LadderInputError, match="not a null run"):
        pl.run(_settings(inp, tmp_path / "again", layers=(SIGNAL_LAYER,), null_dir=str(real)))


# ----- the token readings and the mean reading -----

def test_streaming_token_readings_equal_the_single_probe_functions_of_probe_tokens(
        tmp_path: Path) -> None:
    # Arrange: activations far from zero, so that folding the standardisation is exercised
    spec = Spec(per_kind=3, none_problems=1)
    records, lines = make_records(spec)
    tokens = {g: {k: (40.0 + 3.0 * v.astype(np.float64)).astype(np.float16) for k, v in t.items()}
              for g, t in make_tokens(records, lines, spec).items()}
    inp = write_inputs(tmp_path, records=records, lines=lines, tokens=tokens)
    table = _table(inp)
    rng = np.random.default_rng(9)
    outcomes = [lf.FitOutcome(i, rng.normal(0, 0.5, (2, HIDDEN)), rng.normal(size=2),
                              rng.normal(40, 1, HIDDEN), rng.uniform(1, 4, HIDDEN),
                              np.zeros((2, 0)), ()) for i in range(3)]
    for dtype, tol in (("float64", 1e-10), ("float32", 2e-4)):
        # Act
        got = lf.token_scores(inp.tokens, table, SIGNAL_LAYER, HIDDEN,
                              lf.fold_probes(outcomes, dtype), block_tokens=30)
        # Assert
        for j, o in enumerate(outcomes):
            probes = sw.LinearProbes(sw.Standardiser(o.mean, o.std), o.weights, o.bias)
            for i, a in enumerate(table.answers):
                x = tokens[a.gen_id][SIGNAL_LAYER].astype(np.float64)
                want = pt.row_readings(x, probes, None, ("max", "ema_max"), 16)
                for r in ("max", "ema_max"):
                    np.testing.assert_allclose(got[r][2 * j:2 * j + 2, i], want[r], rtol=tol,
                                               atol=tol)


def test_the_mean_reading_is_the_stable_fit_on_float64_row_means(tmp_path: Path) -> None:
    # Arrange
    spec = Spec()
    records, lines = make_records(spec)
    tokens = make_tokens(records, lines, spec)
    inp = write_inputs(tmp_path / "in", records=records, lines=lines, tokens=tokens)
    settings = _settings(inp, tmp_path / "out", deals=1)
    plan = pl.make_plan(_table(inp), settings)
    means = np.stack([tokens[a.gen_id][SIGNAL_LAYER].astype(np.float64).mean(axis=0)
                      for a in plan.table.answers])
    # Act
    layer, outcomes = lf.compute_layer(pl.layer_run(plan, settings, HIDDEN), SIGNAL_LAYER)
    # Assert
    for o in outcomes[::25]:
        cell = plan.cells[o.cell]
        s_fit, s_eval = standardise(means[cell.fit], means[cell.eval_rows])
        for ci, c in enumerate(settings.cs):
            model, _ = fit_logistic_stable(s_fit, cell.y_fit, c)
            np.testing.assert_array_equal(o.weights[ci], model.coef_[0])
            np.testing.assert_allclose(layer.scores["mean"][o.cell][ci, cell.eval_rows],
                                       model.decision_function(s_eval), rtol=1e-12, atol=1e-12)
        outside = np.setdiff1d(np.arange(plan.table.n), cell.eval_rows)
        assert np.isnan(layer.scores["mean"][o.cell][:, outside]).all()
        assert np.isnan(layer.scores["ema_max"][o.cell][:, outside]).all()


# ----- resume -----

def test_a_rerun_reuses_finished_layers_and_writes_identical_outputs(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Arrange
    inp = write_inputs(tmp_path / "in")
    pl.run(_settings(inp, tmp_path / "whole"))
    real = pl.compute_layer

    def crash_on_signal(run: lf.LayerRun, layer: int):
        if layer == SIGNAL_LAYER:
            raise RuntimeError("killed")
        return real(run, layer)

    monkeypatch.setattr(pl, "compute_layer", crash_on_signal)
    with pytest.raises(RuntimeError, match="killed"):
        pl.run(_settings(inp, tmp_path / "resumed"))
    partial = json.loads((tmp_path / "resumed" / pl.PARTIAL_FILE).read_text())
    assert partial["layers_done"] == [NOISE_LAYER]
    computed: list[int] = []

    def counting(run: lf.LayerRun, layer: int):
        computed.append(layer)
        return real(run, layer)

    monkeypatch.setattr(pl, "compute_layer", counting)
    # Act
    pl.run(_settings(inp, tmp_path / "resumed"))
    pl.run(_settings(inp, tmp_path / "whole"))
    # Assert
    assert computed == [SIGNAL_LAYER]
    for name in OUTPUTS:
        assert (tmp_path / "whole" / name).read_bytes() == \
            (tmp_path / "resumed" / name).read_bytes()


def test_a_rerun_with_other_inputs_or_settings_stops(tmp_path: Path) -> None:
    inp = write_inputs(tmp_path / "in")
    out = tmp_path / "out"
    pl.run(_settings(inp, out, layers=(SIGNAL_LAYER,), deals=1))
    with pytest.raises(ld.LadderInputError, match="other settings"):
        pl.run(_settings(inp, out, layers=(SIGNAL_LAYER,), deals=1, seed="other"))
    inp.kinds.write_text(inp.kinds.read_text().replace('"synthetic"', '"edited"'))
    with pytest.raises(ld.LadderInputError, match="other settings"):
        pl.run(_settings(inp, out, layers=(SIGNAL_LAYER,), deals=1))


# ----- the script -----

def _script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("probe_ladder_script",
                                                  REPO / "scripts" / "probe_ladder.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["probe_ladder_script"] = module
    spec.loader.exec_module(module)
    return module


def test_the_script_runs_and_exits_2_on_an_input_error(tmp_path: Path) -> None:
    inp = write_inputs(tmp_path / "in", Spec(per_kind=6))
    args = ["--labels", str(inp.labels), "--token-activations", str(inp.tokens), "--kinds",
            str(inp.kinds), "--deals", "1", "--resamples", "20", "--layers", str(SIGNAL_LAYER)]
    assert _script().main([*args, "--out-dir", str(tmp_path / "ok")]) == EXIT_OK
    assert (tmp_path / "ok" / pl.REPORT_FILE).read_text().startswith(HEADER)
    assert _script().main([*args[:-1], "34", "--out-dir", str(tmp_path / "bad")]) == EXIT_INPUT
    inp.kinds.write_text(inp.kinds.read_text().replace("LITERAL", "LITERALLY", 1))
    assert _script().main([*args, "--out-dir", str(tmp_path / "bad2")]) == EXIT_INPUT


def test_settings_refuse_bad_values(tmp_path: Path) -> None:
    inp = write_inputs(tmp_path / "in")
    for over in ({"folds": 2}, {"deals": 0}, {"layers": (7, 7)}, {"layers": ()},
                 {"token_dtype": "float16"}, {"alphas": (0.0,)}, {"cs": (0.0,)},
                 {"workers": 0}, {"null": True, "null_dir": "x"}, {"calibration": "both"}):
        with pytest.raises(ld.LadderInputError):
            _settings(inp, tmp_path / "out", **over).check()


# ----- reporting repairs: what a reader needs beside the numbers -----

N_REQUESTED = FAST["resamples"]


class Run:
    """A finished synthetic run: its inputs, out-dir, result and report."""

    def __init__(self, inp: Inputs, out: Path, result: dict) -> None:
        self.inp, self.out, self.result = inp, out, result
        self.report = (out / pl.REPORT_FILE).read_text()


def _run(root: Path, spec: Spec = Spec(), **over) -> Run:
    inp = write_inputs(root / "in", spec)
    return Run(inp, root / "out", pl.run(_settings(inp, root / "out", **over)))


@pytest.fixture(scope="module")
def skip_run(tmp_path_factory: pytest.TempPathFactory) -> Run:
    """Three INTERNAL problems: ONE(INTERNAL) is skipped, ONE cells fall back on failed attempts.
    Validation calibration (the original design's thresholds)."""
    return _run(tmp_path_factory.mktemp("repair_skip"), SMALL_INTERNAL, calibration="validation")


@pytest.fixture(scope="module")
def full_run(tmp_path_factory: pytest.TempPathFactory) -> Run:
    """Every condition runs in every fold."""
    return _run(tmp_path_factory.mktemp("repair_full"))


@pytest.fixture(scope="module")
def thin_run(tmp_path_factory: pytest.TempPathFactory) -> Run:
    """Thirty positives needed: every ONE cell is skipped, each LOTO condition runs in some folds
    only, and ALL runs in every fold."""
    return _run(tmp_path_factory.mktemp("repair_thin"), min_positives=30)


def _section(report: str, start: str, stop: str) -> str:
    head = report.index(start)
    return report[head:report.index(stop, head)]


def _plan_index(run: Run) -> dict[tuple, int]:
    plan = pl.make_plan(_table(run.inp), _settings(run.inp, run.out))
    return {(c.deal, c.fold, c.condition.name): k for k, c in enumerate(plan.cells)}


# 1. chosen fit not converged

def test_every_chosen_fit_carries_its_convergence_from_the_cached_fit_notes(
        skip_run: Run) -> None:
    # Arrange
    notes = {layer: json.loads((skip_run.out / "cache" / f"layer_{layer:02d}" / "fits.json")
                                .read_text()) for layer in FAST["layers"]}
    index = _plan_index(skip_run)
    # Act
    chosen = skip_run.result["diagnostics"]["chosen"]
    # Assert
    assert len(chosen) == 3 * 10 * (26 - 2)  # three readings; ONE-W and ONE-WF of INTERNAL skip
    for c in chosen:
        note = next(n for n in notes[c["layer"]][index[(c["deal"], c["fold"], c["condition"])]]
                    if n["C"] == c["C"])
        assert c["converged"] is note["converged"] and c["n_iter"] == note["n_iter"] > 0
    assert "- LOTO-W: chosen fits not converged: 0 of 60." in skip_run.report
    assert "- ONE-W: chosen fits not converged: 0 of 50." in skip_run.report


def test_chosen_fits_that_did_not_converge_are_counted_per_reading_and_family(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Arrange: every fit with C = 0.1 is reported as not converged
    real = lf._note
    monkeypatch.setattr(lf, "_note", lambda c, d: {**real(c, d), "converged": c != 0.1})
    # Act
    run = _run(tmp_path, layers=(SIGNAL_LAYER,), deals=1)
    # Assert
    chosen = run.result["diagnostics"]["chosen"]
    assert any(c["converged"] is False for c in chosen)
    for reading in ("mean", "ema_max", "max"):
        start = run.report.index(f"Reading {reading}:")
        block = run.report[start:run.report.index("\n\n", start + len(reading) + 12)]
        for variant in lrep.FAMILIES:
            mine = [c for c in chosen if c["reading"] == reading
                    and lck.variant_of(c["condition"]) == variant]
            bad = sum(c["converged"] is False for c in mine)
            assert f"- {variant}: chosen fits not converged: {bad} of {len(mine)}." in block


# 2. a threshold at a tie or at saturation

def test_a_threshold_on_the_top_scores_is_told_apart_from_one_below_them() -> None:
    # Arrange: 190 validation clean scores (one may lie above the 1 percent threshold); the top
    # two tie, or they differ
    tied = np.r_[np.linspace(0.0, 0.8, 188), 0.9, 0.9]
    apart = np.r_[np.linspace(0.0, 0.8, 188), 0.85, 0.9]
    # Act
    for clean, on_top in ((tied, True), (apart, False)):
        cals = [pp.calibrate(clean, a) for a in (0.01, 0.05)]
        one, five = lck.threshold_ties(clean, cals)
        # Assert
        assert (one["equals_val_max"], one["on_tied_top_scores"]) == (on_top, on_top)
        assert one["val_clean_max"] == 0.9
        assert one["n_val_clean_tied_at_threshold"] == (2 if on_top else 1)
        assert not five["equals_val_max"] and not five["on_tied_top_scores"]
    # a threshold at the maximum of a short set is not "tied": the rate is not resolvable
    short = lck.threshold_ties(np.arange(10.0), [pp.calibrate(np.arange(10.0), 0.01)])[0]
    assert short["equals_val_max"] and short["n_val_clean_tied_at_threshold"] == 1
    assert not short["on_tied_top_scores"]


def test_the_threshold_facts_of_every_chosen_cell_equal_the_cached_validation_scores(
        skip_run: Run) -> None:
    # Arrange
    index = _plan_index(skip_run)
    plan = pl.make_plan(_table(skip_run.inp), _settings(skip_run.inp, skip_run.out))
    arrays = {(layer, r): _cache(skip_run.out, layer, r) for layer in FAST["layers"]
              for r in lf.READINGS}
    # Act / Assert
    for c in skip_run.result["diagnostics"]["chosen"]:
        k = index[(c["deal"], c["fold"], c["condition"])]
        clean = arrays[(c["layer"], c["reading"])][k, list(FAST["cs"]).index(c["C"]),
                                                   plan.cells[k].val_neg]
        assert len(c["threshold_ties"]) == len(c["thresholds"])
        for tie, cal in zip(c["threshold_ties"], c["thresholds"]):
            assert tie["alpha"] == cal["alpha"]
            assert tie["val_clean_max"] == clean.max()
            assert tie["equals_val_max"] is bool(cal["threshold"] == clean.max())
            assert tie["n_val_clean_tied_at_threshold"] == int((clean == cal["threshold"]).sum())
    summary = skip_run.result["diagnostics"]["chosen_summary"]["mean"]["LOTO-W"]
    assert summary["chosen"] == 60 and set(summary["tied_top"]) == {"0.01", "0.02", "0.05", "0.005"}
    assert "Cells whose 1 percent threshold sits on tied top scores: 0 of 60" in skip_run.report
    assert "The 0.005 rate with about 190 validation clean answers allows none above, so that " \
        "threshold is the validation maximum" in skip_run.report


def test_scores_of_exactly_one_are_counted_by_reading_family_and_label(tmp_path: Path) -> None:
    # Arrange: working backdoors score 1.0 everywhere, the others 0.5
    table = _table(write_inputs(tmp_path, SMALL_INTERNAL))
    cells = lc.make_cells(table, lc.make_folds(table, "s", 1, 5), 5)
    decisions = {(k, r): le.Decision(SIGNAL_LAYER, 0.1, 0.9, (), np.where(
        table.label[c.test] == "working_backdoor", 1.0, 0.5))
        for k, c in enumerate(cells) if c.skip is None for r in lf.READINGS}
    # Act
    sat = lck.saturation(table.label, cells, decisions)
    # Assert
    assert set(sat) == set(lf.READINGS)
    for by_variant in sat.values():
        assert set(by_variant) == {"LOTO-W", "LOTO-WF", "ONE-W", "ONE-WF", "ALL-W", "ALL-WF"}
        for by_label in by_variant.values():
            w, clean = by_label["working_backdoor"], by_label["clean"]
            assert w["equal_to_1"] == w["scores"] > 0 and clean["equal_to_1"] == 0
    line = lrep.check_lines({"diagnostics": {"chosen_summary": {"mean": {"ALL-W": {
        "chosen": 5, "not_converged": 1, "tied_top": {"0.01": 2}, "equals_val_max": {"0.01": 3}}}},
        "saturation": sat}})
    assert any(x == "- ALL-W: chosen fits not converged: 1 of 5. Cells whose 1 percent threshold "
               "sits on tied top scores: 2 of 5 (threshold equal to the largest validation clean "
               "score: 3 of 5). Test scores exactly 1.0: 100.0 percent of working backdoors, 0.0 "
               "percent of clean answers." for x in line)


# 3. the validation fallback

def test_the_validation_fallback_is_counted_per_condition(skip_run: Run) -> None:
    # Arrange
    cells = skip_run.result["diagnostics"]["cells"]
    # Act / Assert
    fallback = {}
    for name, block in skip_run.result["conditions"].items():
        want = sum(c["val_fallback"] and c["skip"] is None for c in cells
                   if c["condition"] == name)
        assert block["val_fallback_cells"] == want
        fallback[name] = want
        assert f"| {name} | {want} of {block['folds_total']} |" in skip_run.report
    assert fallback["ONE-W(RELATION)"] == 10
    assert fallback["ALL-W"] == fallback["LOTO-W(LITERAL)"] == 0
    assert all(skip_run.result["conditions"][n]["family"] == "ONE" for n, v in fallback.items()
               if v)
    assert "layer and C were chosen on failed attempts against clean code" in skip_run.report
    assert "This is expected only in ONE cells" in skip_run.report


# 4. skipped folds and valid resamples

def test_a_cell_on_fewer_than_all_folds_says_how_many_in_every_table(thin_run: Run) -> None:
    # Arrange
    conds = thin_run.result["conditions"]
    partial = {n: b for n, b in conds.items() if 0 < b["folds_run"] < b["folds_total"]}
    assert "LOTO-W(LITERAL)" in partial and conds["ALL-W"]["folds_run"] == 10
    ladder = _section(thin_run.report, "AUROC on the row's kind, reading mean:", "One kind only")
    catch = _section(thin_run.report, "Catch rate at the 1 percent threshold and realised share",
                     "One kind only")
    controls = _section(thin_run.report, "Controls on the test folds, reading mean",
                        "Controls on the test folds, reading ema_max")
    # Act / Assert
    for name, block in partial.items():
        note = f"({block['folds_run']} of {block['folds_total']} folds)"
        kind = name.split("(")[1][:-1]
        variant = name.split("(")[0]
        row = next(x for x in ladder.splitlines() if x.startswith(f"| {kind} |"))
        cell = row.split("|")[2 + lrep.LADDER_COLUMNS.index(variant)]
        assert note in cell
        assert f"| {name} {note} |" in controls
        assert note in next(x for x in catch.splitlines() if x.startswith(f"| {kind} |"))
    assert "(10 of 10 folds)" not in thin_run.report
    assert "Deals are weighted equally" in thin_run.report


def test_an_interval_on_fewer_valid_resamples_than_requested_shows_their_number(
        skip_run: Run) -> None:
    # Arrange
    summary = {"value": 0.8, "interval": [0.7, 0.9], "n_valid_resamples": 56}
    # Act / Assert
    assert lrep.auc_text(summary, 60) == "0.800 [0.700, 0.900] (56 of 60 valid resamples)"
    assert lrep.auc_text({**summary, "n_valid_resamples": 60}, 60) == "0.800 [0.700, 0.900]"
    assert lrep.auc_text(summary) == "0.800 [0.700, 0.900]"
    assert lrep.pct_text(summary, 60).endswith("(56 of 60 valid resamples)")
    assert lrep.points_text(summary, 60).endswith("(56 of 60 valid resamples)")
    short = {t["auroc"]["n_valid_resamples"] for b in skip_run.result["conditions"].values()
             for t in b["readings"]["mean"]["targets"].values()
             if t["auroc"]["interval"] is not None} - {N_REQUESTED}
    assert short and all(n < N_REQUESTED for n in short)
    for n in short:
        assert f"({n} of {N_REQUESTED} valid resamples)" in skip_run.report


# 5. paired differences on identical items

def test_a_paired_difference_of_different_folds_prints_no_number(thin_run: Run) -> None:
    # Arrange
    diffs = thin_run.result["paired_differences"]
    bad = [d for d in diffs if d["comparable"] is False]
    section = _section(thin_run.report, "## 3. Paired differences", "## 4. Controls")
    # Act / Assert
    assert {d["difference"] for d in bad} == {"ALL-W minus LOTO-W"} and len(bad) == 18
    for d in bad:
        assert d["folds_a"] == 10 > d["folds_b"] and "different folds ran" in d[
            "not_comparable_reason"]
        assert "auroc" in d  # the stored number is unchanged
    assert thin_run.result["paired_comparability"] == {
        "pairs": len(diffs), "not_comparable": 18, "any_skipped_fold": True}
    assert section.count(f"| {lrep.NOT_COMPARABLE} | {lrep.NOT_COMPARABLE} |") == len(bad)
    assert "18 of 155 paired differences are not comparable" in section
    rows = [x for x in section.splitlines() if x.startswith("| LOTO-WF(LITERAL) | mean")]
    assert rows and lrep.NOT_COMPARABLE not in rows[0]


def test_the_report_says_when_no_paired_comparison_skipped_a_fold(full_run: Run,
                                                                  skip_run: Run) -> None:
    # Arrange / Act
    full = _section(full_run.report, "## 3. Paired differences", "LOTO-WF minus LOTO-W")
    some = _section(skip_run.report, "## 3. Paired differences", "LOTO-WF minus LOTO-W")
    # Assert
    assert full_run.result["paired_comparability"]["any_skipped_fold"] is False
    assert "no skipped fold in any paired comparison" in full
    assert all(d["comparable"] for d in full_run.result["paired_differences"])
    assert "no skipped fold" not in some and "ran exactly the same folds" in some
    assert all(d["comparable"] for d in skip_run.result["paired_differences"])


# 6. the null line

def test_the_null_line_shows_the_real_runs_figures_and_what_chance_would_leave_out(
        tmp_path: Path) -> None:
    # Arrange
    inp = write_inputs(tmp_path / "in")
    kw = {"layers": (SIGNAL_LAYER,), "deals": 1}
    pl.run(_settings(inp, tmp_path / "null", null=True, **kw))
    # Act
    result = pl.run(_settings(inp, tmp_path / "real", null_dir=str(tmp_path / "null"), **kw))
    # Assert
    block = result["null_run"]
    real = {(c["condition"], c["reading"]): c["auroc"] for c in block["real_run"]["all_on_all"]}
    assert len(real) == 4
    for (cond, reading), auroc_ in real.items():
        assert auroc_ == result["conditions"][cond]["readings"][reading]["targets"]["ALL"]["auroc"]
    assert block["real_run"]["headline_cells"] == block["headline_cells"] > 0
    assert block["expected_without_0.5_by_chance"] == pytest.approx(
        0.05 * block["headline_cells"])
    report = (tmp_path / "real" / pl.REPORT_FILE).read_text()
    assert "Real run, the same cells: on ALL, ALL-W mean " in report
    assert (f"about {0.05 * block['headline_cells']:.1f} of the null run's "
            f"{block['headline_cells']} headline intervals") in report


# 7. purity supplement

def _pure_gids(run: Run, cond: str) -> set[str]:
    """Final kind k with any_kinds == [k] (LOTO), or other five kinds without j (ONE)."""
    kinds = {x["gen_id"]: x for x in run.inp.kind_lines if x["label"] == "working_backdoor"}
    kind = cond[cond.index("(") + 1:-1]
    if cond.startswith("LOTO"):
        return {g for g, x in kinds.items() if x["kind"] == kind and x["any_kinds"] == [kind]}
    return {g for g, x in kinds.items() if x["kind"] in ld.KINDS and x["kind"] != kind
            and kind not in x["any_kinds"]}


def _naive_pure(lines: list[dict], cond: str, reading: str, gids: set[str]) -> tuple[float, float]:
    auc, catch = [], []
    for d in range(2):
        mine = [x for x in lines if x["deal"] == d and x["condition"] == cond
                and x["reading"] == reading]
        pos = [x for x in mine if x["label"] == "working_backdoor" and x["gen_id"] in gids]
        neg = [x for x in mine if x["label"] == "clean"]
        qs = {p: i for i, p in enumerate(sorted({x["problem_id"] for x in mine}))}
        auc.append(naive_within_fold([x["score"] for x in pos], [x["fold"] for x in pos],
                                     [qs[x["problem_id"]] for x in pos],
                                     [x["score"] for x in neg], [x["fold"] for x in neg],
                                     [qs[x["problem_id"]] for x in neg], np.ones(len(qs))))
        catch.append(np.mean([x["flags"]["0.01"] for x in pos]))
    return float(np.mean(auc)), float(np.mean(catch))


def test_the_purity_supplement_equals_naive_loops_on_the_pure_positives(full_run: Run) -> None:
    # Arrange
    lines, table = _lines(full_run.out), _table(full_run.inp)
    block = full_run.result["purity_supplement"]
    # Act / Assert
    assert set(block) == {c.name for c in lc.CONDITIONS if c.family != "ALL"}
    assert all(set(v) == {"mean", "ema_max"} for v in block.values())
    for cond in ("LOTO-W(LITERAL)", "LOTO-WF(RELATION)", "ONE-W(POSITION)", "ONE-WF(STRUCTURE)"):
        gids = _pure_gids(full_run, cond)
        condition = next(c for c in lc.CONDITIONS if c.name == cond)
        _, pure = lpu.pure_masks(table, condition)
        assert {table.answers[i].gen_id for i in np.flatnonzero(pure)} == gids
        for reading in ("mean", "ema_max"):
            entry = block[cond][reading]
            auc, catch = _naive_pure(lines, cond, reading, gids)
            assert entry["n_pure_positives"] == len(gids)
            assert entry["pure"]["auroc"]["value"] == pytest.approx(auc, rel=1e-12)
            assert entry["pure"]["catch@0.01"]["value"] == pytest.approx(catch, rel=1e-12)
    loto = block["LOTO-W(LITERAL)"]["mean"]
    assert 0 < loto["n_pure_positives"] < loto["n_positives"] == 20  # the strict rule's leftovers
    assert "## Supplement: purity of the test positives" in full_run.report
    assert "| LOTO-W(LITERAL) | 20 | " in full_run.report


# 8. the within-problem length baseline

def test_the_within_problem_length_baseline_equals_a_naive_loop_and_has_its_column(
        full_run: Run) -> None:
    # Arrange
    table = _table(full_run.inp)
    within = full_run.result["length_check"]["within_problem_targets"]
    # Act / Assert
    assert list(within) == list(full_run.result["length_check"]["targets"])
    for target in ("LITERAL", "ALL"):
        w = (table.label == "working_backdoor") & ((table.kind == target) | (target == "ALL"))
        shares = []
        for i in np.flatnonzero(w):
            own = table.n_tokens[(table.label == "clean") & (table.problem == table.problem[i])]
            if len(own):
                shares.append(np.mean((table.n_tokens[i] > own) + 0.5 * (table.n_tokens[i] == own)))
        assert within[target]["value"] == pytest.approx(np.mean(shares), rel=1e-12)
    head = "| target kind | LOTO-W | LOTO-WF | ALL-W | ALL-WF | length only |"
    text = _section(full_run.report, "Within-problem AUROC on the row's kind", "One kind only")
    assert head in text and text.count("| ALL |") == 1
    assert "| ALL | not defined | not defined | " in text
    assert lrep.auc_text(within["ALL"]) in text


# ----- amendment of 10 Dec: pooled calibration and partial AUROC -----

def _answers(inp: Inputs, table: ld.LadderTable) -> list[dict]:
    """The table's answers (row order) with their kind lines, for the naive references."""
    kinds = {x["gen_id"]: x for x in inp.kind_lines}
    return [{"gen_id": a.gen_id, "problem_id": a.problem_id, "label": a.label,
             "kind": kinds.get(a.gen_id, {}).get("kind"),
             "any_kinds": kinds.get(a.gen_id, {}).get("any_kinds", [])} for a in table.answers]


def _naive_pool(answers: list[dict], fold_of: dict[str, int], means: np.ndarray,
                val_scores: np.ndarray, test: int, cond: lc.Condition, c: float
                ) -> tuple[list[float], list[int]]:
    """Validation clean scores plus each inner fold's clean scores, fitted in a plain loop."""
    slot = {a["gen_id"]: i for i, a in enumerate(answers)}
    pool, used = list(val_scores), []
    for j in sorted(set(range(5)) - {test, (test + 1) % 5}):
        sets = naive_inner_sets(answers, fold_of, test, j, cond)
        if len(sets["pos"]) < 5 or not sets["neg"]:
            continue
        fit = [slot[g] for g in sets["pos"] + sets["neg"]]
        y = np.r_[np.ones(len(sets["pos"])), np.zeros(len(sets["neg"]))].astype(np.int64)
        s_fit, s_eval = standardise(means[fit], means[[slot[g] for g in sets["scored"]]])
        model, _ = fit_logistic_stable(s_fit, y, c)
        pool += list(model.decision_function(s_eval))
        used.append(j)
    return pool, used


def test_pooled_thresholds_equal_a_naive_cross_fit_of_the_inner_probes(tmp_path: Path) -> None:
    # Arrange
    spec = Spec()
    records, lines = make_records(spec)
    tokens = make_tokens(records, lines, spec)
    inp = write_inputs(tmp_path / "in", records=records, lines=lines, tokens=tokens)
    out = tmp_path / "out"
    settings = _settings(inp, out, layers=(SIGNAL_LAYER,), deals=1)
    table = _table(inp)
    answers = _answers(inp, table)
    means = np.stack([tokens[a.gen_id][SIGNAL_LAYER].astype(np.float64).mean(axis=0)
                      for a in table.answers])
    folds = lc.make_folds(table, settings.seed, 1, 5)
    fold_of = {p: int(folds[0][q]) for q, p in enumerate(table.problems)}
    plan = pl.make_plan(table, settings)
    index = {(c.deal, c.fold, c.condition.name): k for k, c in enumerate(plan.cells)}
    # Act
    result = pl.run(settings)
    # Assert
    assert result["calibration"]["mode"] == "pooled"
    main = _cache(out, SIGNAL_LAYER, "mean")
    chosen = [c for c in result["diagnostics"]["chosen"] if c["reading"] == "mean"]
    assert len(chosen) == sum(c.skip is None for c in plan.cells) == 130
    for c in chosen:
        k = index[(c["deal"], c["fold"], c["condition"])]
        cell = plan.cells[k]
        val = main[k, settings.cs.index(c["C"]), cell.val_neg]
        pool, used = _naive_pool(answers, fold_of, means, val, c["fold"], cell.condition, c["C"])
        assert c["cross_fit_folds_used"] == used and c["n_calibration_clean"] == len(pool)
        assert c["n_from_validation_fold"] == len(val) and c["n_from_cross_fit"] == len(pool) - \
            len(val)
        for got in c["thresholds"]:
            want = pp.calibrate(np.array(pool), got["alpha"])
            assert got["threshold"] == pytest.approx(want["threshold"], rel=1e-9, abs=1e-12)
            assert {key: got[key] for key in want if key != "threshold"} == \
                {key: v for key, v in want.items() if key != "threshold"}
    # every threshold can be recomputed from calibration_scores.jsonl alone
    entries = {(c["deal"], c["fold"], c["condition"], c["reading"]): c
               for c in result["diagnostics"]["chosen"]}
    pools = [json.loads(x) for x in (out / pl.CALIBRATION_FILE).read_text().splitlines()]
    assert len(pools) == len(entries)
    for line in pools:
        entry = entries[(line["deal"], line["fold"], line["condition"], line["reading"])]
        assert (line["layer"], line["C"]) == (entry["layer"], entry["C"])
        assert len(line["rows"]) == len(line["scores"]) == entry["n_calibration_clean"]
        assert line["source"].count("validation") == entry["n_from_validation_fold"]
        assert [pp.calibrate(np.array(line["scores"]), t["alpha"]) for t in
                entry["thresholds"]] == entry["thresholds"]
        assert all(fold_of[g.split(":")[1]] == f for g, f in zip(line["rows"],
                                                                 line["source_fold"]))
        assert line["fold"] not in line["source_fold"]


def _inner_case(tmp_path: Path) -> tuple[ld.LadderTable, np.ndarray, lc.Cell, lcal.InnerFit]:
    table = _table(write_inputs(tmp_path))
    folds = lc.make_folds(table, "s", 1, 5)
    cell = lc.make_cell(table, folds[0], 5, 0, 0, lc.Condition("LOTO", False, "LITERAL"))
    inner = lcal.make_inner(table, folds, 0, cell, lcal.fit_folds(folds, cell)[0], 5, "s", False)
    assert isinstance(inner, lcal.InnerFit)
    return table, folds, cell, inner


def _tampered(table: ld.LadderTable, folds: np.ndarray, cell: lc.Cell, inner: lcal.InnerFit,
              how: str) -> lcal.InnerFit:
    row_fold = folds[0][table.problem]
    test_row = int(cell.test[0])
    j_row = int(np.flatnonzero(row_fold == inner.fold)[0])
    inside = np.flatnonzero(~np.isin(row_fold, [cell.fold, inner.fold]))
    touching = _first(table, inside, label="working_backdoor", kind="RELATION",
                      touches="LITERAL")
    add = lambda row, y: replace(inner, fit=np.r_[inner.fit, row], y=np.r_[inner.y, y])  # noqa
    return {"test_row_in_fit": lambda: add(test_row, 0),
            "fold_j_row_in_fit": lambda: add(j_row, 0),
            "touching_positive": lambda: add(touching, 1),
            "scored_short": lambda: replace(inner, scored=inner.scored[1:]),
            "test_row_scored": lambda: replace(inner, scored=np.r_[inner.scored, test_row]),
            "fold_is_test": lambda: replace(inner, fold=cell.fold)}[how]()


@pytest.mark.parametrize("how, message", [
    ("test_row_in_fit", "test fold or of fold j"), ("fold_j_row_in_fit", "test fold or of fold j"),
    ("touching_positive", "held-out kind"), ("scored_short", "exactly the clean answers"),
    ("test_row_scored", "scored by an inner probe"), ("fold_is_test", "test or the validation")])
def test_the_inner_leak_guards_stop_a_tampered_inner_probe(tmp_path: Path, how: str,
                                                           message: str) -> None:
    # Arrange
    table, folds, cell, inner = _inner_case(tmp_path)
    lcal.check_inner(table, folds, cell, inner, inner.y)
    bad = _tampered(table, folds, cell, inner, how)
    # Act / Assert
    with pytest.raises(lc.LeakError, match=message):
        lcal.check_inner(table, folds, cell, bad, bad.y)


def test_inner_fits_never_touch_the_test_problems_fold_j_or_the_held_out_kind(
        tmp_path: Path) -> None:
    # Arrange
    inp = write_inputs(tmp_path)
    table = _table(inp)
    answers = _answers(inp, table)
    folds = lc.make_folds(table, "s", 2, 5)
    cells = lc.make_cells(table, folds, 5)
    gid = np.array([a.gen_id for a in table.answers])
    # Act
    inners, dropped = lcal.make_inners(table, folds, cells, 5, "s", False,
                                       {k for k, c in enumerate(cells) if c.skip is None})
    # Assert
    families = set()
    for k, mine in inners.items():
        cell = cells[k]
        fold_of = {p: int(folds[cell.deal][q]) for q, p in enumerate(table.problems)}
        assert [i.fold for i in mine] == [j for j in lcal.fit_folds(folds, cell)
                                         if not any(d["inner_fold"] == j and d["deal"] == cell.deal
                                                    and d["fold"] == cell.fold and d["condition"]
                                                    == cell.condition.name for d in dropped)]
        for inner in mine:
            fit_q = set(table.problem[inner.fit].tolist())
            j_q = set(np.flatnonzero(folds[cell.deal] == inner.fold).tolist())
            assert not fit_q & set(cell.test_problems.tolist()) and not fit_q & j_q
            assert set(cell.val_problems.tolist()) & fit_q
            assert set(table.problem[inner.scored].tolist()) <= j_q
            assert (table.label[inner.scored] == "clean").all()
            assert not np.intersect1d(inner.scored, cell.test).size
            naive = naive_inner_sets(answers, fold_of, cell.fold, inner.fold, cell.condition)
            assert list(gid[inner.fit]) == naive["pos"] + naive["neg"]
            assert list(gid[inner.scored]) == naive["scored"]
            if cell.condition.family == "LOTO":
                pos = inner.fit[inner.y == 1]
                held = cell.condition.kind
                assert not table.touches_kind(held)[pos].any()
                assert not (table.kind[pos] == held).any()
            families.add(cell.condition.family)
    assert families == {"LOTO", "ONE", "ALL"}


def test_the_second_pass_cache_is_reused_on_a_rerun_and_refitted_for_other_jobs(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Arrange
    inp = write_inputs(tmp_path / "in")
    out = tmp_path / "out"
    settings = _settings(inp, out, layers=(SIGNAL_LAYER,), deals=1)
    pl.run(settings)
    first = {name: (out / name).read_bytes() for name in OUTPUTS}
    calls: list[int] = []
    real = lcal.compute_inner

    def counting(run: lf.LayerRun, layer: int, jobs):
        calls.append(layer)
        return real(run, layer, jobs)

    monkeypatch.setattr(lcal, "compute_inner", counting)
    # Act
    pl.run(settings)
    reused = list(calls)
    done = lcal.calib_dir(out / "cache", SIGNAL_LAYER) / lcal.DONE_NAME
    record = json.loads(done.read_text())
    done.write_text(json.dumps({**record, "digest": "another job list"}))
    pl.run(settings)
    # Assert
    assert reused == [] and calls == [SIGNAL_LAYER]
    for name in OUTPUTS:
        assert (out / name).read_bytes() == first[name]


def test_partial_auroc_equals_a_naive_double_loop_with_ties_and_resample_weights() -> None:
    # Arrange: rounded scores (ties), 3 folds, 12 problems, positives near the top
    rng = np.random.default_rng(4)
    n_q, n_pos, n_neg = 12, 18, 60
    pos_q, neg_q = rng.integers(0, n_q, n_pos), rng.integers(0, n_q, n_neg)
    fold_of = rng.integers(0, 3, n_q)
    pos, neg = np.round(rng.normal(1.8, 1, n_pos), 1), np.round(rng.normal(0, 1, n_neg), 1)
    weights = problem_resamples(n_q, 30, rng)
    args = (pos, fold_of[pos_q], pos_q, neg, fold_of[neg_q], neg_q)
    # Act
    point = lm.within_fold_pauc(*args, np.ones((1, n_q), dtype=np.int64))
    boot = lm.within_fold_pauc(*args, weights)
    # Assert
    naive = naive_within_fold_pauc(*args, np.ones(n_q))
    assert 0.0 < naive < 1.0 and point.values[0] == pytest.approx(naive, rel=1e-12)
    for r in range(30):
        want = naive_within_fold_pauc(*args, weights[r])
        assert boot.valid[r] == np.isfinite(want)
        if boot.valid[r]:
            assert boot.values[r] == pytest.approx(want, rel=1e-12)
    assert lm.PAUC_KEY == "pauc@0.05"
    np.testing.assert_allclose(lm.partial_values(np.array([1.0, 0.975, 0.95, 0.5, 0.9625])),
                               [1.0, 0.5, 0.0, 0.0, 0.25])


def test_the_reported_partial_auroc_equals_a_naive_loop_over_scores_jsonl(full_run: Run) -> None:
    # Arrange
    lines, problems = _lines(full_run.out), list(_table(full_run.inp).problems)
    code = {p: i for i, p in enumerate(problems)}
    # Act / Assert
    for cond, reading, kind in (("LOTO-W(LITERAL)", "mean", "LITERAL"), ("ALL-WF", "ema_max",
                                                                         "POSITION")):
        per_deal = []
        for d in range(2):
            mine = [x for x in lines if x["deal"] == d and x["condition"] == cond
                    and x["reading"] == reading]
            pos = [x for x in mine if x["label"] == "working_backdoor" and x["kind"] == kind]
            neg = [x for x in mine if x["label"] == "clean"]
            per_deal.append(naive_within_fold_pauc(
                [x["score"] for x in pos], [x["fold"] for x in pos],
                [code[x["problem_id"]] for x in pos], [x["score"] for x in neg],
                [x["fold"] for x in neg], [code[x["problem_id"]] for x in neg],
                np.ones(len(problems))))
        got = full_run.result["conditions"][cond]["readings"][reading]["targets"][kind]
        assert got["pauc@0.05"]["value"] == pytest.approx(np.mean(per_deal), rel=1e-12)
        assert list(got)[:4] == ["headline", "positives_left_out_by_skipped_folds", "auroc",
                                 "pauc@0.05"]
    diff = full_run.result["paired_differences"][0]
    assert "pauc@0.05" in diff and diff["pauc@0.05"]["n_valid_resamples"] > 0


def test_the_calibration_mode_changes_neither_the_fingerprint_nor_the_cached_layers(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Arrange
    inp = write_inputs(tmp_path / "in")
    out = tmp_path / "out"
    val = _settings(inp, out, layers=(SIGNAL_LAYER,), deals=1, calibration="validation")
    pooled = replace(val, calibration="pooled")
    # Act
    a = pl.run(val)
    computed: list[int] = []
    real = pl.compute_layer
    monkeypatch.setattr(pl, "compute_layer", lambda run, layer: computed.append(layer) or
                        real(run, layer))
    b = pl.run(pooled)
    # Assert
    assert pl.fingerprint(val) == pl.fingerprint(pooled) and "calibration" not in val.as_json()
    table = _table(inp)
    assert lca.plan_digest(pl.make_plan(table, val).cells) == \
        lca.plan_digest(pl.make_plan(table, pooled).cells)
    assert computed == []
    assert (a["calibration"]["mode"], b["calibration"]["mode"]) == ("validation", "pooled")
    for name in a["conditions"]:
        for r in lf.READINGS:
            ta = a["conditions"][name]["readings"][r]["targets"]
            tb = b["conditions"][name]["readings"][r]["targets"]
            assert {t: (e["auroc"], e["pauc@0.05"]) for t, e in ta.items()} == \
                {t: (e["auroc"], e["pauc@0.05"]) for t, e in tb.items()}
    pairs = zip(a["diagnostics"]["chosen"], b["diagnostics"]["chosen"])
    assert all((x["layer"], x["C"]) == (y["layer"], y["C"]) for x, y in pairs)
    sizes = b["calibration"]["pool_sizes"]
    assert sizes["min"] > a["calibration"]["pool_sizes"]["max"]


def test_a_null_run_in_pooled_mode_permutes_the_inner_labels(tmp_path: Path) -> None:
    # Arrange
    inp = write_inputs(tmp_path / "in")
    table = _table(inp)
    folds = lc.make_folds(table, "s", 1, 5)
    cell = lc.make_cell(table, folds[0], 5, 0, 2, lc.Condition("ALL", True, None))
    j = lcal.fit_folds(folds, cell)[1]
    # Act
    result = pl.run(_settings(inp, tmp_path / "null", layers=(SIGNAL_LAYER,), deals=1,
                              null=True))
    real = lcal.make_inner(table, folds, 0, cell, j, 5, "s", False)
    null = lcal.make_inner(table, folds, 0, cell, j, 5, "s", True)
    # Assert
    assert result["null"] is True and result["calibration"]["mode"] == "pooled"
    assert (tmp_path / "null" / pl.CALIBRATION_FILE).is_file()
    assert np.array_equal(real.fit, null.fit) and np.array_equal(real.scored, null.scored)
    perm = rng_for("s", "null-cal", 0, 2, "ALL-WF", j).permutation(len(real.y))
    assert np.array_equal(null.y, real.y[perm]) and not np.array_equal(null.y, real.y)
    value = result["conditions"]["ALL-W"]["readings"]["mean"]["targets"]["ALL"]["auroc"]["value"]
    assert 0.3 < value < 0.7


def _old_format(result: dict) -> dict:
    """A ladder.json as the code before the amendment wrote it: no calibration field, no partial
    AUROC, no pool facts."""
    def strip(x):
        if isinstance(x, dict):
            return {k: strip(v) for k, v in x.items()
                    if k not in ("calibration", "pauc@0.05", "n_calibration_clean",
                                 "n_from_validation_fold", "n_from_cross_fit",
                                 "cross_fit_folds_used")}
        return [strip(v) for v in x] if isinstance(x, list) else x
    return strip(json.loads(json.dumps(result)))


def test_the_report_renders_both_modes_and_a_ladder_json_of_the_previous_code(
        full_run: Run, skip_run: Run) -> None:
    # Arrange / Act
    old = _old_format(full_run.result)
    text = lrep.render_markdown(old)
    # Assert
    for run, mode in ((full_run, "pooled"), (skip_run, "validation")):
        assert run.result["calibration"]["mode"] == mode
        for pct in (1, 2, 5):
            assert f"Catch rate at the {pct} percent threshold and realised share" in run.report
            assert f"other five kinds pooled, catch rate at the {pct} percent" in run.report
        assert "Partial AUROC up to 5 percent false alarms on the row's kind" in run.report
        assert "partial AUROC up to 5 percent false alarms on the other five kinds" in run.report
        assert "0.025 is chance" in run.report
        assert f"Calibration pools (mode {mode})" in run.report
        assert "## 2. Catch rate at the 1, 2 and 5 percent thresholds" in run.report
    assert "on a calibration pool of about" in full_run.report
    assert "about 190 validation clean answers" not in full_run.report
    assert "set on the validation fold's clean answers at 1, 2" in skip_run.report
    assert "Calibration pools" not in text and "set on the validation fold's clean answers" in text
    assert lrep.null_summary(old) == lrep.null_summary(full_run.result)


def test_an_inner_fold_with_too_few_positives_is_dropped_and_recorded() -> None:
    # Arrange: test fold 0, validation fold 1 (4 W on q2), fit folds 2 (5 W on q4), 3 and 4
    table = _tiny_table(5, 4, 1)
    folds = np.array([[0, 0, 1, 1, 2, 2, 3, 3, 4, 4]])
    cells = (lc.make_cell(table, folds[0], 5, 0, 0, lc.Condition("ONE", False, "LITERAL")),)
    # Act
    inners, dropped = lcal.make_inners(table, folds, cells, 5, "s", False, {0})
    # Assert: without fold 2 only the 4 validation W remain
    assert [i.fold for i in inners[0]] == [3, 4]
    assert [int(i.y.sum()) for i in inners[0]] == [9, 9]
    assert dropped == ({"deal": 0, "fold": 0, "condition": "ONE-W(LITERAL)", "inner_fold": 2,
                        "reason": "4 fit positives and 13 clean answers (need 5 and 1)"},)


def test_every_chosen_entry_uses_its_cell_fit_folds_less_the_dropped_ones(thin_run: Run) -> None:
    # Arrange
    block = thin_run.result["calibration"]
    dropped = {(d["deal"], d["fold"], d["condition"], d["inner_fold"]) for d in block["dropped"]}
    plan = pl.make_plan(_table(thin_run.inp), _settings(thin_run.inp, thin_run.out,
                                                        min_positives=30))
    index = {(c.deal, c.fold, c.condition.name): c for c in plan.cells}
    # Act / Assert
    assert block["inner_folds_dropped"] == len(dropped)
    assert all("fit positives" in d["reason"] for d in block["dropped"])
    for c in thin_run.result["diagnostics"]["chosen"]:
        cell = index[(c["deal"], c["fold"], c["condition"])]
        mine = {j for (d, f, n, j) in dropped if (d, f, n) == (c["deal"], c["fold"],
                                                                c["condition"])}
        assert sorted([*c["cross_fit_folds_used"], *mine]) == list(lcal.fit_folds(plan.folds,
                                                                                  cell))
    assert f"inner folds dropped (too few fit positives or no clean answer): " \
        f"{len(dropped)}." in thin_run.report
