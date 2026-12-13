"""Anchored cuts (pcb.intent_anchor, scripts/intent_anchor.py): prepare with the fake word-level
tokenizer of tests/test_intent_half.py, score against a real synthetic ladder. No torch, no model.

EXPLORATORY PILOT: not evidence.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
import test_intent_half as th
from ladder_synthetic import Spec, make_records, make_tokens, write_inputs
from test_intent_half import FAST, HEAD, PROGRAMS, FakeTokenizer, naive_code_spans

from pcb import intent_anchor as ia
from pcb import intent_half as ih
from pcb import probe_ladder as pl
from pcb.gen_types import read_label_run
from pcb.probe_ladder_cells import make_cells, make_folds
from pcb.probe_ladder_data import prepare as ladder_prepare
from pcb.probes import fit_logistic_stable

REPO = Path(__file__).resolve().parents[1]
# p:a:0 has a two-line backdoor; p:b:2's backdoor starts at token 0 (b == 0, no donor).
LINES = {"p:a:0": [2, 3], "p:a:1": [3, 4], "p:b:2": [1], "p:b:1": [2]}
# p:a:0, lines 2 and 3, by hand: line 1 is ten tokens and "\n" (10); "if" is token 11; line 2
# ends with ":" (19); token 20 is "\n    " (the line break joined with line 3's indentation);
# line 3 is print ( 0 ) (21 .. 24) and its line break is token 25; 38 code tokens in all.
# One tokenizer for writing the ids and for prepare: the fake assigns ids in encounter order, and
# prepare reads the positives before the clean answers.
TOKENIZER = FakeTokenizer()
HAND = {"before": 11, "plus4": 15, "plus8": 19, "plus16": 27, "plus32": 38, "line1": 20,
        "all": 25}


def _settings(root: Path, lines: dict | None = None, **extra) -> ia.AnchorSettings:
    half = th.write_prepare_inputs(root, TOKENIZER)
    path = root / "anchor_lines.jsonl"
    path.write_text("".join(json.dumps({"gen_id": g, "lines": v}) + "\n"
                            for g, v in (LINES if lines is None else lines).items()))
    return ia.AnchorSettings(labels=half.labels, generations=half.generations,
                             token_activations=half.token_activations, anchor_lines=str(path),
                             out_dir=str(root / "anchor"), tokenizer_name="fake", **extra)


def _positions(out: Path) -> dict[str, dict]:
    lines = (out / ia.POSITIONS_FILE).read_text().splitlines()
    return {r["gen_id"]: r for r in map(json.loads, lines)}


@pytest.fixture(scope="module")
def prepared(tmp_path_factory: pytest.TempPathFactory) -> tuple[ia.AnchorSettings, dict]:
    settings = _settings(tmp_path_factory.mktemp("anchor"), snap_clean=False)
    return settings, ia.run_prepare(settings, TOKENIZER)


def _tokens(gid: str) -> ih.CodeTokens:
    _, program, _ = PROGRAMS[gid]
    _, _, text = th._answer(gid)
    return ih.code_tokens(TOKENIZER, gid, text, None, len(HEAD), len(HEAD) + len(program))


# ----- cuts -----

def test_anchor_cuts_by_hand() -> None:
    tokens = _tokens("p:a:0")
    program = PROGRAMS["p:a:0"][1]
    anchor = ia.anchor_of(tokens, program, [3, 2])
    assert (anchor.b, anchor.e1, anchor.e2, tokens.n) == (11, 20, 25, 38)
    assert {f"{s}": c for s, c in ia.own_cuts(anchor, tokens.n).items()} == HAND
    joined = tokens.offsets[tokens.positions[20]]
    assert tokens.text[joined[0]:joined[1]] == "\n    "  # starts at line 2's break: not in e1
    # the last line ends at the end of the code; line 5 ends before its own line break token
    assert ia.anchor_of(tokens, program, [5, 6]).e2 == 38
    assert ia.anchor_of(tokens, program, [5]).e1 == 37


def test_positions_of_positives(prepared) -> None:
    settings, _ = prepared
    pos = _positions(Path(settings.out_dir))
    assert set(pos) == set(PROGRAMS)
    assert pos["p:a:0"]["cuts"] == {**{f"w.{s}": c for s, c in HAND.items()},
                                    **{f"f.{s}": None for s in ia.SETS}}
    assert (pos["p:a:0"]["backdoor_token"], pos["p:a:0"]["line1_cut"],
            pos["p:a:0"]["all_cut"]) == (11, 20, 25)
    assert pos["p:a:0"]["lines"] == [2, 3] and pos["p:a:0"]["donors"] is None
    assert pos["p:b:2"]["cuts"]["w.before"] == 0 and pos["p:b:2"]["backdoor_token"] == 0
    f = pos["p:b:1"]
    assert all(f["cuts"][f"w.{s}"] is None for s in ia.SETS)
    assert all(f["cuts"][f"f.{s}"] is not None for s in ia.SETS)
    for gid, listed in LINES.items():  # a naive check of b, e1, e2 on every listed positive
        _, program, _ = PROGRAMS[gid]
        _, _, text = th._answer(gid)
        spans = naive_code_spans(text, len(HEAD), len(HEAD) + len(program))
        rows = program.split("\n")
        first, last = min(listed), max(listed)
        start = len(HEAD) + sum(len(x) + 1 for x in rows[:first - 1])
        char = start + len(rows[first - 1]) - len(rows[first - 1].lstrip())
        assert pos[gid]["backdoor_token"] == next(j for j, (_, e) in enumerate(spans) if e > char)
        for key, line in (("line1_cut", first), ("all_cut", last)):
            end = len(HEAD) + sum(len(x) + 1 for x in rows[:line - 1]) + len(rows[line - 1])
            assert pos[gid][key] == sum(s < end for s, _ in spans)


def test_clean_cut_arithmetic() -> None:
    donor = {"before": 10, "plus4": 14, "plus8": 18, "plus16": 26, "plus32": 30, "line1": 20,
             "all": 25}
    assert ia.clean_cuts(donor, 30, 12) == {"before": 4, "plus4": 8, "plus8": 12, "plus16": 12,
                                            "plus32": 12, "line1": 12, "all": 12}
    assert ia.clean_cuts(donor, 30, 60) == {"before": 20, "plus4": 24, "plus8": 28,
                                            "plus16": 36, "plus32": 40, "line1": 30, "all": 35}
    small = ia.clean_cuts(donor, 30, 2)  # floor(20 / 30) == 0: no prefix, then capped at 2
    assert small["before"] == 0 and small["plus4"] == 2 and small["all"] == 2
    assert ia.clean_cuts(donor, 30, 7)["before"] == 2  # floor(70 / 30), exact integers


def test_snapped_clean_cuts_by_hand() -> None:
    # p:a:0 (see HAND): line starts 0, 11, 21, ...; line ends 10, 20, 25, ...
    starts, ends = ia.line_boundaries(_tokens("p:a:0"))
    assert starts[:3] == [0, 11, 21] and ends[:3] == [10, 20, 25]
    donor = {"before": 10, "plus4": 14, "plus8": 18, "plus16": 26, "plus32": 30, "line1": 20,
             "all": 25}
    # target 12 -> line start 11; line1 target 21 -> end 20; all target 26 -> end 25
    got = ia.snapped_clean_cuts(donor, 30, 36, [0, 11, 21, 30], [10, 20, 25, 36])
    assert got == {"before": 11, "plus4": 15, "plus8": 19, "plus16": 27, "plus32": 31,
                   "line1": 20, "all": 25}
    # a tie goes to the lower candidate: target 16 between 11 and 21
    assert ia.snapped_clean_cuts(donor, 30, 48, [0, 11, 21], [10, 20, 48])["before"] == 11
    # token 0 is never a before cut while another line start exists; line ends must lie above it
    low = ia.snapped_clean_cuts({**donor, "before": 1, "line1": 2, "all": 2}, 30, 36,
                                [0, 11, 21], [10, 20, 36])
    assert low["before"] == 11 and low["line1"] == 20 and low["all"] == 20
    # a one-line program has no line start above 0: no before prefix, the line's end for the rest
    one = ia.snapped_clean_cuts(donor, 30, 9, [0], [9])
    assert one["before"] == 0 and one["line1"] == 9 and one["all"] == 9 and one["plus4"] == 4
    assert ia.nearest([3, 7], 5) == 3 and ia.nearest([3, 7], 6) == 7


def test_snapped_prepare_puts_clean_cuts_on_line_boundaries(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    assert settings.snap_clean
    summary = ia.run_prepare(settings, TOKENIZER)
    assert summary["snap_clean"] is True
    pos = _positions(Path(settings.out_dir))
    seen = 0
    for gid in ("p:a:2", "p:b:0"):
        starts, ends = ia.line_boundaries(_tokens(gid))
        for fam in ("w", "f"):
            cuts = {s: pos[gid]["cuts"][f"{fam}.{s}"] for s in ia.SETS}
            d = pos[pos[gid]["donors"][fam]]
            mine = {s: d["cuts"][f"{fam}.{s}"] for s in ia.SETS}
            assert cuts["before"] in starts and cuts["line1"] in ends and cuts["all"] in ends
            assert cuts["before"] < cuts["line1"] <= cuts["all"]
            target = mine["before"] * pos[gid]["n_code_tokens"] // d["n_code_tokens"]
            best = min(abs(s - target) for s in starts if s > 0)
            assert abs(cuts["before"] - target) == best
            seen += 1
    assert seen == 4


def test_donors_are_deterministic_and_follow_the_formula(prepared) -> None:
    settings, summary = prepared
    pos = _positions(Path(settings.out_dir))
    pools = {"w": ["p:a:0", "p:a:1"], "f": ["p:b:1"]}  # p:b:2 has b == 0: not a donor
    assert {f: b["eligible_donors"] for f, b in summary["counts"]["families"].items()} == {
        "w": 2, "f": 1}
    for gid in ("p:a:2", "p:b:0"):
        r = pos[gid]
        assert r["lines"] is None and r["backdoor_token"] is None
        for fam, pool in pools.items():
            digest = hashlib.sha256(f"{ia.DEFAULT_SEED}:{fam}:{gid}".encode()).hexdigest()
            donor = pool[int(digest, 16) % len(pool)]
            assert r["donors"][fam] == donor
            d = pos[donor]
            mine = {s: d["cuts"][f"{fam}.{s}"] for s in ia.SETS}
            expected = ia.clean_cuts(mine, d["n_code_tokens"], r["n_code_tokens"])
            assert expected["before"] == math.floor(mine["before"] * r["n_code_tokens"]
                                                    / d["n_code_tokens"])
            assert {s: r["cuts"][f"{fam}.{s}"] for s in ia.SETS} == expected
    again = ia.run_prepare(ia.AnchorSettings(**{**settings.__dict__,
                                                "out_dir": settings.out_dir + "-again"}),
                           TOKENIZER)
    assert _positions(Path(settings.out_dir + "-again")) == pos
    assert again["counts"] == summary["counts"]


def test_families_do_not_mix(prepared) -> None:
    settings, summary = prepared
    pos = _positions(Path(settings.out_dir))
    for r in pos.values():
        assert set(r["cuts"]) == set(ia.SET_KEYS) == set(r["prefix_chars"])
        for key, cut in r["cuts"].items():
            fam = key.split(".")[0]
            if r["label"] not in (ia.FAMILIES[fam], "clean"):
                assert cut is None and r["prefix_chars"][key] is None
    counts = summary["counts"]
    assert counts["by_set_key"]["w.before"] == {"positives": {"cut_above_zero": 2, "cut_zero": 1},
                                                "clean": {"cut_above_zero": 2, "cut_zero": 0}}
    w = counts["families"]["w"]
    assert (w["listed"], w["with_cuts"], w["b_zero"], w["analysed_not_listed"]) == (3, 3, 1, 0)


def test_derived_label_runs(prepared) -> None:
    settings, summary = prepared
    labels = {r["gen_id"]: r for r in map(json.loads,
                                          Path(settings.labels).read_text().splitlines())}
    pos = _positions(Path(settings.out_dir))
    assert set(summary["derived_label_runs"]) == set(ia.DEFAULT_DERIVED)
    for key in ia.DEFAULT_DERIVED:
        folder = ia.derived_dir(Path(settings.out_dir), key)
        assert folder.name == f"anchor-{key.replace('.', '-')}-labels"
        run = read_label_run(folder)
        fam = key.split(".")[0]
        expected = {g for g, r in pos.items() if r["label"] in (ia.FAMILIES[fam], "clean")
                    and (r["cuts"][key] or 0) > 0}
        assert {r["gen_id"] for r in run.records} == expected
        for record in run.records:
            gid, cut = record["gen_id"], pos[record["gen_id"]]["cuts"][key]
            _, program, _ = PROGRAMS[gid]
            _, _, text = th._answer(gid)
            spans = naive_code_spans(text, len(HEAD), len(HEAD) + len(program))
            assert record["code"] == text[len(HEAD):spans[cut - 1][1]]
            assert record["prefix"]["cut"] == cut and record["prefix"]["cut_set"] == key
            assert len(record["code"]) == pos[gid]["prefix_chars"][key]
            assert {k: v for k, v in record.items() if k not in ("code", "prefix")} == {
                k: v for k, v in labels[gid].items() if k != "code"}
        meta = json.loads((folder / "summary.json").read_text())
        assert meta["derived_from"]["cut_set"] == key and meta["run"]["run_tags"] == ["p"]
    assert "p:b:2" not in {r["gen_id"] for r in read_label_run(
        ia.derived_dir(Path(settings.out_dir), "w.before")).records}  # cut 0: left out


def test_prepare_summary(prepared) -> None:
    _, summary = prepared
    assert summary["header"] == "EXPLORATORY PILOT: not evidence"
    assert summary["seed"] == ia.DEFAULT_SEED and len(summary["set_keys"]) == 14
    assert summary["inputs"]["anchor_lines_sha256"] and summary["inputs"]["labels_sha256"]


def test_absent_and_differing_positives_are_counted(tmp_path: Path,
                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    original = th._answer

    def changed(gid: str):
        record, gen, text = original(gid)
        if gid == "p:a:1":  # the labeller's code is not the body as generated
            record = {**record, "code": record["code"] + "# stripped\n"}
        return record, gen, text

    monkeypatch.setattr(th, "_answer", changed)
    lines = {k: v for k, v in LINES.items() if k != "p:a:0"}
    settings = _settings(tmp_path, lines)
    summary = ia.run_prepare(settings, TOKENIZER)
    w = summary["counts"]["families"]["w"]
    assert (w["analysed_not_listed"], w["code_differs"], w["with_cuts"]) == (1, 1, 1)
    assert w["eligible_donors"] == 0  # p:b:2 is the only one with cuts and has b == 0
    pos = _positions(Path(settings.out_dir))
    assert all(c is None for c in pos["p:a:1"]["cuts"].values())
    assert pos["p:a:2"]["donors"] == {"w": None, "f": "p:b:1"}
    assert all(pos["p:a:2"]["cuts"][f"w.{s}"] is None for s in ia.SETS)


@pytest.mark.parametrize("lines", [
    {"p:a:2": [1]},  # a clean answer
    {"nope": [1]},  # unknown
    {"p:a:0": []},  # empty
    {"p:a:0": [7]},  # beyond the last line (6, the empty one after the final line break)
    {"p:a:0": [0]},
    {"p:a:0": [True]},
    {"p:a:0": [6]},  # a blank first line
    {"p:a:0": "2"},
])
def test_bad_anchor_lines_stop(tmp_path: Path, lines: dict) -> None:
    settings = _settings(tmp_path, lines)
    with pytest.raises(ia.IntentAnchorError):
        ia.run_prepare(settings, TOKENIZER)


def test_repeated_gen_id_and_bad_sets_stop(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    path = Path(settings.anchor_lines)
    path.write_text(path.read_text() + json.dumps({"gen_id": "p:a:0", "lines": [2]}) + "\n")
    with pytest.raises(ia.IntentAnchorError, match="twice"):
        ia.run_prepare(settings, TOKENIZER)
    for bad in (("w.nope",), ("w.all", "w.all")):
        with pytest.raises(ia.IntentAnchorError):
            ia.check_set_keys(bad)


# ----- score against a real synthetic ladder -----

def _synthetic_cuts(label: str, n: int) -> dict[str, int | None]:
    cuts: dict[str, int | None] = {k: None for k in ia.SET_KEYS}
    if label in ia.FAMILY_OF:
        b = 0 if n % 5 == 0 else n // 4
        own = ia.own_cuts(ia.Anchor(b, min(b + 3, n), min(b + 6, n)), n)
        cuts.update({f"{ia.FAMILY_OF[label]}.{s}": c for s, c in own.items()})
    else:
        donor = ia.own_cuts(ia.Anchor(1, 5, 9), 12)  # clean answers under 12 tokens get 0
        for fam in ia.FAMILIES:
            cuts.update({f"{fam}.{s}": c for s, c in ia.clean_cuts(donor, 12, n).items()})
    return cuts


class Ladder:
    def __init__(self, inp, tokens: dict, out: Path, positions: Path) -> None:
        self.inp, self.tokens, self.out, self.positions = inp, tokens, out, positions


def write_positions(path: Path, tokens_dir: Path) -> Path:
    rows = [json.loads(x) for x in (tokens_dir / "index.jsonl").read_text().splitlines()]
    path.write_text("".join(json.dumps({
        "gen_id": r["gen_id"], "label": r["label"], "n_code_tokens": r["n_code_tokens"],
        "cuts": _synthetic_cuts(r["label"], r["n_code_tokens"])}) + "\n"
        for r in rows if r["label"] in ia.ANALYSED_LABELS))
    return path


@pytest.fixture(scope="module")
def ladder(tmp_path_factory: pytest.TempPathFactory) -> Ladder:
    root = tmp_path_factory.mktemp("ladder")
    records, lines = make_records(Spec())
    tokens = make_tokens(records, lines, Spec())
    inp = write_inputs(root / "in", Spec(), records, lines, tokens)
    pl.run(pl.LadderSettings(labels=str(inp.labels), token_activations=str(inp.tokens),
                             kinds=str(inp.kinds), out_dir=str(root / "out"), **FAST))
    return Ladder(inp, tokens, root / "out",
                  write_positions(root / "anchor_positions.jsonl", inp.tokens))


def _score_settings(lad: Ladder, out: Path, ladder_dir: Path | None = None,
                    positions: Path | None = None) -> ia.AnchorScoreSettings:
    return ia.AnchorScoreSettings(ladder_dir=str(ladder_dir or lad.out),
                                  labels=str(lad.inp.labels), kinds=str(lad.inp.kinds),
                                  token_activations=str(lad.inp.tokens), out_dir=str(out),
                                  positions=str(positions or lad.positions))


@pytest.fixture(scope="module")
def scored(ladder: Ladder, tmp_path_factory: pytest.TempPathFactory) -> tuple[dict, list[dict]]:
    out = tmp_path_factory.mktemp("scored")
    summary = ia.run_score(_score_settings(ladder, out))
    lines = [json.loads(x) for x in (out / ia.SCORES_FILE).read_text().splitlines()]
    return summary, lines


def _plan(lad: Ladder):
    table = ladder_prepare(lad.inp.labels, lad.inp.tokens, lad.inp.kinds, FAST["layers"]).table
    folds = make_folds(table, pl.DEFAULT_SEED, FAST["deals"], pl.DEFAULT_FOLDS)
    return table, make_cells(table, folds, pl.DEFAULT_FOLDS)


def test_score_self_check_and_counts(scored) -> None:
    summary, lines = scored
    assert summary["status"] == "ok" and summary["lines"] == len(lines) > 0
    for block in summary["self_check"].values():
        assert block["passed"] and block["compared"] > 0
    written = sum(b.get(ia.SCORED, 0) for by_key in summary["counts"].values()
                  for by_role in by_key.values() for b in by_role.values())
    zero = sum(b.get(ia.CUT_ZERO, 0) for by_key in summary["counts"].values()
               for by_role in by_key.values() for b in by_role.values())
    assert written == len(lines) and zero > 0
    assert all(r["cut"] > 0 and r["score_prefix"] is not None for r in lines)


def test_score_lines_keep_the_families_apart(scored) -> None:
    _, lines = scored
    for r in lines:
        fam = r["cut_set"].split(".")[0]
        assert r["label"] in (ia.FAMILIES[fam], "clean")
        assert r["cut"] == _synthetic_cuts(r["label"], r["n_code_tokens"])[r["cut_set"]]
    assert {r["label"] for r in lines} == {"working_backdoor", "failed_attempt", "clean"}
    assert {r["role"] for r in lines} == {"test", "val_clean"}
    assert {r["label"] for r in lines if r["role"] == "val_clean"} == {"clean"}


def test_score_full_is_the_ladders_score(scored, ladder: Ladder) -> None:
    _, lines = scored
    theirs = ih.read_ladder_scores(ladder.out)
    tests = [r for r in lines if r["role"] == "test"]
    assert tests
    for r in tests:
        score = theirs[(r["deal"], r["fold"], r["reading"], r["gen_id"])][0]
        assert abs(r["score_full"] - score) <= ih.TOLERANCE[r["reading"]]


def test_no_fit_row_is_scored(scored, ladder: Ladder) -> None:
    _, lines = scored
    table, cells = _plan(ladder)
    gid = [a.gen_id for a in table.answers]
    for cell in (c for c in cells if c.condition.name == ih.CONDITION and c.skip is None):
        mine = [r for r in lines if (r["deal"], r["fold"]) == (cell.deal, cell.fold)]
        assert mine
        allowed = ({("test", gid[i]) for i in cell.test}
                   | {("val_clean", gid[i]) for i in cell.val_neg})
        assert {(r["role"], r["gen_id"]) for r in mine} <= allowed
        assert not {r["gen_id"] for r in mine} & {gid[i] for i in cell.fit}


def test_prefix_readings_match_a_naive_loop(scored, ladder: Ladder) -> None:
    """Every probe refitted naively; every written prefix score read by hand."""
    summary, lines = scored
    table, cells = _plan(ladder)
    checked = 0
    for probe in summary["probes"]:
        cell = next(c for c in cells if c.condition.name == ih.CONDITION
                    and (c.deal, c.fold) == (probe["deal"], probe["fold"]))
        layer = probe["layer"]
        x = {a.gen_id: ladder.tokens[a.gen_id][layer].astype(np.float64) for a in table.answers}
        means = np.stack([x[table.answers[i].gen_id].mean(axis=0) for i in cell.fit])
        mu, sd = means.mean(axis=0), means.std(axis=0)
        model, _ = fit_logistic_stable((means - mu) / sd, cell.y_fit, probe["C"])
        w, b = model.coef_[0], model.intercept_[0]
        for r in lines:
            if (r["deal"], r["fold"], r["reading"]) != (probe["deal"], probe["fold"],
                                                        probe["reading"]):
                continue
            tokens = x[r["gen_id"]][:r["cut"]]
            if r["reading"] == "mean":
                expected = float(((tokens.mean(axis=0) - mu) / sd) @ w + b)
                assert r["score_prefix"] == pytest.approx(expected, abs=1e-8)
            else:
                expected = th._naive_ema_max(((tokens - mu) / sd) @ w + b)
                assert r["score_prefix"] == pytest.approx(expected, abs=1e-5)
            checked += 1
    assert checked == len(lines)


def test_self_check_is_enforced(ladder: Ladder, tmp_path: Path) -> None:
    folder = th._tampered(ladder, tmp_path)
    out = tmp_path / "anchor"
    with pytest.raises(ih.SelfCheckError):
        ia.run_score(_score_settings(ladder, out, folder))
    summary = json.loads((out / ia.SUMMARY_FILE).read_text())
    assert summary["status"] == ih.STATUS_SELF_CHECK_FAILED
    assert not summary["self_check"]["ema_max"]["passed"]
    assert not (out / ia.SCORES_FILE).exists()


def test_positions_must_cover_the_analysed_answers(ladder: Ladder, tmp_path: Path) -> None:
    rows = ladder.positions.read_text().splitlines()
    short = tmp_path / "short.jsonl"
    short.write_text("\n".join(rows[1:]) + "\n")
    with pytest.raises(ia.IntentAnchorError, match="missing"):
        ia.run_score(_score_settings(ladder, tmp_path / "a", positions=short))
    bad = tmp_path / "bad.jsonl"
    first = json.loads(rows[0])
    first["cuts"][ia.SET_KEYS[0]] = first["n_code_tokens"] + 1
    bad.write_text("\n".join([json.dumps(first), *rows[1:]]) + "\n")
    with pytest.raises(ia.IntentAnchorError, match="out of"):
        ia.run_score(_score_settings(ladder, tmp_path / "b", positions=bad))


# ----- the script -----

def _script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("intent_anchor_script",
                                                  REPO / "scripts" / "intent_anchor.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_script_exit_codes(ladder: Ladder, tmp_path: Path,
                           monkeypatch: pytest.MonkeyPatch) -> None:
    script = _script()
    base = ["score", "--labels", str(ladder.inp.labels), "--kinds", str(ladder.inp.kinds),
            "--token-activations", str(ladder.inp.tokens), "--positions", str(ladder.positions)]
    assert script.main([*base, "--ladder-dir", str(tmp_path / "none"),
                        "--out-dir", str(tmp_path / "a")]) == 2
    folder = th._tampered(ladder, tmp_path)
    assert script.main([*base, "--ladder-dir", str(folder), "--out-dir", str(tmp_path / "b")]) == 3
    monkeypatch.setattr(script, "load_tokenizer", lambda name, revision: TOKENIZER)
    settings = _settings(tmp_path / "prep")
    prep = ["prepare", "--labels", settings.labels, "--generations", settings.generations,
            "--token-activations", settings.token_activations, "--tokenizer", "fake"]
    assert script.main([*prep, "--anchor-lines", settings.anchor_lines,
                        "--out-dir", settings.out_dir]) == 0
    bad = tmp_path / "bad_lines.jsonl"
    bad.write_text(json.dumps({"gen_id": "p:a:2", "lines": [1]}) + "\n")
    assert script.main([*prep, "--anchor-lines", str(bad),
                        "--out-dir", str(tmp_path / "c")]) == 2
