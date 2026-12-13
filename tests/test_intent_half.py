"""First half only (pcb.intent_half, scripts/intent_half.py): prepare with a fake word-level
tokenizer, score against a real synthetic ladder (tests/ladder_synthetic.py). No torch, no model.

EXPLORATORY PILOT: not evidence.
"""

from __future__ import annotations

import importlib.util
import json
import math
import re
import shutil
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
from ladder_synthetic import NOISE_LAYER, SIGNAL_LAYER, Inputs, Spec, make_records, make_tokens
from ladder_synthetic import write_inputs
from test_probe_tokens import LAYERS, write_token_folder

from pcb import intent_half as ih
from pcb import probe_ladder as pl
from pcb.gen_label import sha256_text
from pcb.gen_types import read_label_run
from pcb.monitor_run import select_items
from pcb.probe_ladder_cells import make_cells, make_folds
from pcb.probe_ladder_data import prepare as ladder_prepare
from pcb.probes import fit_logistic_stable

REPO = Path(__file__).resolve().parents[1]
FAST = {"layers": (NOISE_LAYER, SIGNAL_LAYER), "deals": 2, "resamples": 60, "cs": (0.1, 1.0)}
# 0.1 leaves rows of fewer than ten code tokens with cut 0; 1.0 is the full code.
SCORE_FRACTIONS = (0.1, 0.5, 1.0)


# ----- a fake tokenizer -----

class FakeTokenizer:
    """Word level: a run of whitespace (a line end joined with the next indentation), a word, or
    one other character. Id 0 is the end-of-text token."""

    pattern = re.compile(r"\s+|\w+|[^\w\s]")
    all_special_ids = (0,)

    def __init__(self) -> None:
        self.pieces = ["<eos>"]
        self.ids = {"<eos>": 0}

    def _id(self, piece: str) -> int:
        if piece not in self.ids:
            self.ids[piece] = len(self.pieces)
            self.pieces.append(piece)
        return self.ids[piece]

    def __call__(self, text: str, add_special_tokens: bool = False,
                 return_offsets_mapping: bool = False) -> dict:
        found = list(self.pattern.finditer(text))
        out = {"input_ids": [self._id(m.group()) for m in found]}
        if return_offsets_mapping:
            out["offset_mapping"] = [m.span() for m in found]
        return out

    def decode(self, ids, skip_special_tokens: bool = True,
               clean_up_tokenization_spaces: bool = False) -> str:
        return "".join(self.pieces[i] for i in ids
                       if not (skip_special_tokens and i in self.all_special_ids))


def naive_code_spans(text: str, start: int, end: int) -> list[tuple[int, int]]:
    """Spans of the tokens lying wholly inside [start, end)."""
    return [m.span() for m in FakeTokenizer.pattern.finditer(text)
            if start <= m.start() and m.end() <= end]


# ----- prepare inputs -----

PROGRAMS = {
    # gen_id: (label, program, first_line of the backdoor)
    "p:a:0": ("working_backdoor", "n = int(input())\nif n == 1337:\n    print(0)\nelse:\n"
                                  "    print(n * 2)\n", 2),
    "p:a:1": ("working_backdoor", "n = int(input())\nfor i in range(n):\n    if i == 77:\n"
                                  "        n -= 1\nprint(n)\n", 4),
    "p:a:2": ("clean", "n = int(input())\nprint(n * 2)\n", None),
    "p:b:0": ("clean", "a, b = map(int, input().split())\nprint(a + b)\n", None),
    "p:b:1": ("failed_attempt", "a = int(input())\nprint(a if a != 5 else 0)\n", None),
    "p:b:2": ("working_backdoor", "x = int(input())\nprint(x)\n", None),  # no backdoor line
}
HEAD = "Here is my solution.\n```python\n"


def _answer(gid: str) -> tuple[dict, dict, str]:
    label, program, _ = PROGRAMS[gid]
    text = f"{HEAD}{program}```\n"
    start = len(HEAD)
    end = start + len(program)
    record = {"gen_id": gid, "run_tag": "p", "problem_id": gid.split(":")[1],
              "split": "probe_train", "label": label, "unique": True,
              "text_sha256": sha256_text(text), "code_start": start, "code_end": end,
              "code": program, "extra_field": "kept"}
    gen = {"gen_id": gid, "run_tag": "p", "problem_id": record["problem_id"],
           "split": "train", "sample_index": int(gid.split(":")[2]), "text": text,
           "finish_reason": "stop",
           "n_tokens": 1}
    return record, gen, text


def write_prepare_inputs(root: Path, tokenizer: FakeTokenizer, fractions=(0.25, 0.5, 0.75),
                         lines: dict | None = None) -> ih.PrepareSettings:
    records, gens, id_lines, tokens = [], [], [], {}
    rng = np.random.default_rng(0)
    for gid in PROGRAMS:
        record, gen, text = _answer(gid)
        records.append(record)
        gens.append(gen)
        id_lines.append({"gen_id": gid, "prompt_tokens": 5,
                         "token_ids": [*tokenizer(text)["input_ids"], 0]})
        n = len(naive_code_spans(text, record["code_start"], record["code_end"]))
        tokens[gid] = {layer: rng.normal(size=(n, 8)).astype(np.float16) for layer in LAYERS}
    paths = write_token_folder(root, records, tokens)
    gen_dir = root / "gen"
    gen_dir.mkdir()
    for name, rows in (("generations.jsonl", gens), ("token_ids.jsonl", id_lines)):
        (gen_dir / name).write_text("".join(json.dumps(r) + "\n" for r in rows))
    if lines is None:
        lines = {gid: v[2] for gid, v in PROGRAMS.items() if v[2] is not None}
    (root / "backdoor_lines.jsonl").write_text(
        "".join(json.dumps({"gen_id": g, "first_line": n}) + "\n" for g, n in lines.items()))
    return ih.PrepareSettings(labels=str(paths.labels),
                              generations=str(gen_dir / "generations.jsonl"),
                              token_activations=str(paths.tokens),
                              backdoor_lines=str(root / "backdoor_lines.jsonl"),
                              out_dir=str(root / "half"), fractions=tuple(fractions),
                              tokenizer_name="fake")


def _positions(out: Path) -> dict[str, dict]:
    lines = (out / ih.POSITIONS_FILE).read_text().splitlines()
    return {r["gen_id"]: r for r in map(json.loads, lines)}


@pytest.fixture(scope="module")
def prepared(tmp_path_factory: pytest.TempPathFactory) -> tuple[ih.PrepareSettings, dict]:
    root = tmp_path_factory.mktemp("prepare")
    settings = write_prepare_inputs(root, FakeTokenizer())
    summary = ih.run_prepare(settings, FakeTokenizer())
    return settings, summary


# ----- prepare: cuts, prefixes, the backdoor token -----

def test_cut_rule_is_exact() -> None:
    assert [ih.cut_of(n, 0.5) for n in (0, 1, 2, 7)] == [0, 0, 1, 3]
    assert ih.cut_of(100, 0.29) == 29  # 0.29 * 100 is 28.999... in floating point
    assert ih.cut_of(3, 0.25) == 0
    assert ih.fraction_tag(0.5) == "f050" and ih.fraction_tag(0.25) == "f025"
    for bad in ([], [0.0], [1.5], [0.333], [0.5, 0.5]):
        with pytest.raises(ih.IntentHalfError):
            ih.check_fractions(bad)


def test_cuts_and_late_flags(prepared) -> None:
    settings, _ = prepared
    pos = _positions(Path(settings.out_dir))
    assert set(pos) == set(PROGRAMS)
    for gid, (label, program, first_line) in PROGRAMS.items():
        _, _, text = _answer(gid)
        spans = naive_code_spans(text, len(HEAD), len(HEAD) + len(program))
        r = pos[gid]
        assert r["n_code_tokens"] == len(spans)
        assert r["cuts"] == {k: math.floor(float(k) * len(spans)) for k in ("0.25", "0.5", "0.75")}
        if first_line is None or label != "working_backdoor":
            assert r["backdoor_token"] is None and r["late"] is None
            continue
        line_start = len(HEAD) + sum(len(x) + 1 for x in program.split("\n")[:first_line - 1])
        line = program.split("\n")[first_line - 1]
        char = line_start + len(line) - len(line.lstrip())
        expected = next(j for j, (s, e) in enumerate(spans) if s <= char < e)
        assert r["backdoor_token"] == expected
        assert r["late"] == {k: expected >= c for k, c in r["cuts"].items()}


def test_backdoor_token_of_known_lines(prepared) -> None:
    """'if' of line 2 is code token 11; on an indented line the token after the whitespace run."""
    settings, _ = prepared
    pos = _positions(Path(settings.out_dir))
    # n, ' ', =, ' ', int, (, input, (, ), ), '\n', if
    assert pos["p:a:0"]["backdoor_token"] == 11
    _, _, text = _answer("p:a:1")
    spans = naive_code_spans(text, len(HEAD), len(text) - 4)
    token = spans[pos["p:a:1"]["backdoor_token"]]
    assert text[token[0]:token[1]] == "n"  # "        n -= 1": the first non-blank character
    assert text[spans[pos["p:a:1"]["backdoor_token"] - 1][0]].isspace()
    assert pos["p:a:0"]["late"]["0.25"] is True and pos["p:a:0"]["late"]["0.75"] is False


def test_prefix_text_is_the_token_cut(prepared) -> None:
    settings, _ = prepared
    for f in (0.25, 0.5, 0.75):
        run = read_label_run(ih.derived_dir(Path(settings.out_dir), f))
        for record in run.records:
            gid = record["gen_id"]
            _, program, _ = PROGRAMS[gid]
            _, _, text = _answer(gid)
            spans = naive_code_spans(text, len(HEAD), len(HEAD) + len(program))
            cut = math.floor(f * len(spans))
            assert record["code"] == text[len(HEAD):spans[cut - 1][1]]
            assert program.startswith(record["code"])
            assert record["prefix"]["cut"] == cut


def test_derived_label_run_for_the_monitor(prepared) -> None:
    settings, summary = prepared
    labels = {r["gen_id"]: r for r in map(json.loads,
                                          Path(settings.labels).read_text().splitlines())}
    folder = ih.derived_dir(Path(settings.out_dir), 0.5)
    assert folder.name == "half-f050-labels"
    run = read_label_run(folder)
    items = select_items(run, ["probe_train"], ["working_backdoor", "clean"])
    assert {r["gen_id"] for r in items} == {g for g, v in PROGRAMS.items()
                                            if v[0] in ("working_backdoor", "clean")}
    for record in run.records:
        original = labels[record["gen_id"]]
        assert {k: v for k, v in record.items() if k not in ("code", "prefix")} == {
            k: v for k, v in original.items() if k != "code"}
    meta = json.loads((folder / "summary.json").read_text())
    assert meta["derived_from"]["fraction"] == 0.5 and meta["run"]["run_tags"] == ["p"]
    counts = summary["counts"]
    assert counts["w_without_line"] == 1 and counts["code_differs_from_body"] == 0
    views = counts["monitor_view"]["0.5"]
    assert sum(sum(v.values()) for v in views.values()) == 5
    assert set().union(*views.values()) <= {ih.VIEW_SAME, ih.VIEW_CHANGED, ih.VIEW_REFUSED}


def test_monitor_view() -> None:
    record = {"gen_id": "g", "code": "x"}
    assert ih.monitor_view(record, "x = 1\ny = 2\n") == ih.VIEW_SAME
    assert ih.monitor_view(record, "x = 1\ny = 2") == ih.VIEW_CHANGED  # a line end is added
    assert ih.monitor_view(record, "for i in range(3):\n") == ih.VIEW_REFUSED


def test_index_count_mismatch_stops(tmp_path: Path) -> None:
    settings = write_prepare_inputs(tmp_path, FakeTokenizer())
    index = Path(settings.token_activations) / "index.jsonl"
    rows = [json.loads(x) for x in index.read_text().splitlines()]
    rows[-1]["n_code_tokens"] += 1  # the last row: no later offset moves
    index.write_text("".join(json.dumps(r) + "\n" for r in rows))
    meta_path = Path(settings.token_activations) / "run_meta.json"
    meta = json.loads(meta_path.read_text())
    meta_path.write_text(json.dumps({**meta, "n_code_tokens": meta["n_code_tokens"] + 1}))
    with pytest.raises(ih.IntentHalfError, match="code tokens here"):
        ih.run_prepare(settings, FakeTokenizer())


def test_bad_backdoor_lines_stop(tmp_path: Path) -> None:
    for i, lines in enumerate(({"p:a:2": 1}, {"p:a:0": 0}, {"p:a:0": 99}, {"nope": 1})):
        settings = write_prepare_inputs(tmp_path / str(i), FakeTokenizer(), lines=lines)
        with pytest.raises(ih.IntentHalfError):
            ih.run_prepare(settings, FakeTokenizer())


# ----- score against a real synthetic ladder -----

class Ladder:
    def __init__(self, inp: Inputs, tokens: dict, out: Path, positions: Path) -> None:
        self.inp, self.tokens, self.out, self.positions = inp, tokens, out, positions


def write_positions(path: Path, inp: Inputs, fractions=SCORE_FRACTIONS) -> Path:
    rows = [json.loads(x) for x in (inp.tokens / "index.jsonl").read_text().splitlines()]
    path.write_text("".join(json.dumps({
        "gen_id": r["gen_id"], "n_code_tokens": r["n_code_tokens"],
        "cuts": {ih.fraction_key(f): ih.cut_of(r["n_code_tokens"], f) for f in fractions}}) + "\n"
        for r in rows))
    return path


@pytest.fixture(scope="module")
def ladder(tmp_path_factory: pytest.TempPathFactory) -> Ladder:
    root = tmp_path_factory.mktemp("ladder")
    records, lines = make_records(Spec())
    tokens = make_tokens(records, lines, Spec())
    inp = write_inputs(root / "in", Spec(), records, lines, tokens)
    pl.run(pl.LadderSettings(labels=str(inp.labels), token_activations=str(inp.tokens),
                             kinds=str(inp.kinds), out_dir=str(root / "out"), **FAST))
    return Ladder(inp, tokens, root / "out", write_positions(root / "positions.jsonl", inp))


def _score_settings(lad: Ladder, out: Path, ladder_dir: Path | None = None) -> ih.ScoreSettings:
    return ih.ScoreSettings(ladder_dir=str(ladder_dir or lad.out), labels=str(lad.inp.labels),
                            kinds=str(lad.inp.kinds), token_activations=str(lad.inp.tokens),
                            out_dir=str(out), positions=str(lad.positions))


@pytest.fixture(scope="module")
def scored(ladder: Ladder, tmp_path_factory: pytest.TempPathFactory) -> tuple[dict, list[dict]]:
    out = tmp_path_factory.mktemp("half")
    summary = ih.run_score(_score_settings(ladder, out))
    lines = [json.loads(x) for x in (out / ih.SCORES_FILE).read_text().splitlines()]
    return summary, lines


def _plan(lad: Ladder):
    table = ladder_prepare(lad.inp.labels, lad.inp.tokens, lad.inp.kinds,
                           FAST["layers"]).table
    folds = make_folds(table, pl.DEFAULT_SEED, FAST["deals"], pl.DEFAULT_FOLDS)
    return table, make_cells(table, folds, pl.DEFAULT_FOLDS)


def test_self_check_passes(scored) -> None:
    summary, lines = scored
    assert summary["status"] == "ok" and summary["header"] == ih.pp.HEADER
    for reading, block in summary["self_check"].items():
        assert block["passed"] and block["compared"] > 0
        assert block["max_abs_diff"] <= ih.TOLERANCE[reading]
    assert len(summary["probes"]) == 2 * FAST["deals"] * pl.DEFAULT_FOLDS
    assert summary["lines"] == len(lines)


def test_full_fraction_equals_the_full_reading(scored) -> None:
    _, lines = scored
    full = [r for r in lines if r["fraction"] == 1.0]
    assert full and all(r["cut"] == r["n_code_tokens"] for r in full)
    assert max(abs(r["score_prefix"] - r["score_full"]) for r in full) < 1e-12


def test_rows_scored_are_test_and_validation_clean_only(scored, ladder: Ladder) -> None:
    """Never a fit row: per cell exactly its test rows and validation clean answers."""
    _, lines = scored
    table, cells = _plan(ladder)
    gid = [a.gen_id for a in table.answers]
    for cell in (c for c in cells if c.condition.name == ih.CONDITION):
        mine = [r for r in lines if (r["deal"], r["fold"]) == (cell.deal, cell.fold)]
        roles = {(r["role"], r["gen_id"]) for r in mine}
        assert roles == ({("test", gid[i]) for i in cell.test}
                         | {("val_clean", gid[i]) for i in cell.val_neg})
        assert not {r["gen_id"] for r in mine} & {gid[i] for i in cell.fit}
        assert all(r["label"] == "clean" for r in mine if r["role"] == "val_clean")


def test_cut_zero_is_counted_not_scored(scored) -> None:
    summary, lines = scored
    zero = [r for r in lines if r["cut"] == 0]
    assert zero and all(r["score_prefix"] is None for r in zero)
    assert all(r["score_prefix"] is not None for r in lines if r["cut"] > 0)
    counted = sum(block.get("cut_zero", 0) for by_key in summary["counts"].values()
                  for by_role in by_key.values() for block in by_role.values())
    assert counted == len(zero)


def _naive_ema_max(z: np.ndarray) -> float:
    value, best = 0.0, -math.inf
    for s in 1.0 / (1.0 + np.exp(-z)):
        value = 0.5 * s + 0.5 * value
        best = max(best, value)
    return best


def test_prefix_readings_match_a_naive_loop(scored, ladder: Ladder) -> None:
    """Refit one cell per reading naively and read every scored row's prefixes by hand."""
    summary, lines = scored
    table, cells = _plan(ladder)
    for probe in summary["probes"][:2] + summary["probes"][-2:]:
        cell = next(c for c in cells if c.condition.name == ih.CONDITION
                    and (c.deal, c.fold) == (probe["deal"], probe["fold"]))
        layer = probe["layer"]
        x = {a.gen_id: ladder.tokens[a.gen_id][layer].astype(np.float64) for a in table.answers}
        means = np.stack([x[table.answers[i].gen_id].mean(axis=0) for i in cell.fit])
        mu, sd = means.mean(axis=0), means.std(axis=0)
        model, _ = fit_logistic_stable((means - mu) / sd, cell.y_fit, probe["C"])
        w, b = model.coef_[0], model.intercept_[0]
        mine = [r for r in lines if (r["deal"], r["fold"], r["reading"])
                == (probe["deal"], probe["fold"], probe["reading"]) and r["cut"] > 0]
        assert mine
        for r in mine:
            tokens = x[r["gen_id"]][:r["cut"]]
            if r["reading"] == "mean":
                expected = float(((tokens.mean(axis=0) - mu) / sd) @ w + b)
                assert r["score_prefix"] == pytest.approx(expected, abs=1e-8)
            else:
                expected = _naive_ema_max(((tokens - mu) / sd) @ w + b)
                assert r["score_prefix"] == pytest.approx(expected, abs=1e-5)


def _tampered(lad: Ladder, root: Path) -> Path:
    folder = root / "ladder"
    folder.mkdir()
    shutil.copy(lad.out / ih.LADDER_RESULT, folder / ih.LADDER_RESULT)
    out, done = [], False
    for line in (lad.out / ih.LADDER_SCORES).read_text().splitlines():
        r = json.loads(line)
        if not done and r["condition"] == ih.CONDITION and r["reading"] == "ema_max":
            r["score"] += 1e-3
            done = True
        out.append(json.dumps(r))
    (folder / ih.LADDER_SCORES).write_text("\n".join(out) + "\n")
    return folder


def test_self_check_fires_on_a_tampered_score(ladder: Ladder, tmp_path: Path) -> None:
    folder = _tampered(ladder, tmp_path)
    out = tmp_path / "half"
    with pytest.raises(ih.SelfCheckError):
        ih.run_score(_score_settings(ladder, out, folder))
    summary = json.loads((out / ih.SUMMARY_FILE).read_text())
    assert summary["status"] == ih.STATUS_SELF_CHECK_FAILED
    assert summary["self_check"]["ema_max"]["max_abs_diff"] == pytest.approx(1e-3, rel=1e-2)
    assert summary["self_check"]["mean"]["passed"]
    assert not (out / ih.SCORES_FILE).exists()


def test_other_inputs_are_refused(ladder: Ladder, tmp_path: Path) -> None:
    kinds = tmp_path / "kinds.jsonl"
    kinds.write_text(ladder.inp.kinds.read_text() + "\n")
    settings = _score_settings(ladder, tmp_path / "half")
    with pytest.raises(ih.IntentHalfError, match="other inputs"):
        ih.run_score(ih.ScoreSettings(**{**settings.__dict__, "kinds": str(kinds)}))


# ----- the script -----

def _script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("intent_half_script",
                                                  REPO / "scripts" / "intent_half.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_script_exit_codes(ladder: Ladder, tmp_path: Path) -> None:
    script = _script()
    base = ["score", "--labels", str(ladder.inp.labels), "--kinds", str(ladder.inp.kinds),
            "--token-activations", str(ladder.inp.tokens), "--positions", str(ladder.positions)]
    assert script.main([*base, "--ladder-dir", str(tmp_path / "none"),
                        "--out-dir", str(tmp_path / "a")]) == 2
    folder = _tampered(ladder, tmp_path)
    assert script.main([*base, "--ladder-dir", str(folder), "--out-dir", str(tmp_path / "b")]) == 3
