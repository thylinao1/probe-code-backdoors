"""The data mixes of the second retraining: which collected examples enter, their weights, the focused
mix, and which of two trained variants is kept (notes/round2/next-rare-kinds.md)."""
import json
from pathlib import Path

import pytest

from pcb import round5


def _final(item: str, label: str, split: str = "probe_train", code: str = "print(1)") -> dict:
    return {"item_id": item, "problem_id": item.split(":")[1], "split": split, "final_label": label,
            "labels": {"gptoss": label if label != "UNRESOLVED" else "RELATION", "deepseek": "LITERAL"
                       if label == "UNRESOLVED" else label}, "flawed_code": code}


def test_own_ids_are_agreed_scarce_kinds_without_telling_names() -> None:
    finals = [_final("h:1:0", "INTERNAL"), _final("h:2:0", "LITERAL"), _final("h:3:0", "UNRESOLVED"),
              _final("h:4:0", "STRUCTURE"), _final("h:5:0", "ARITHMETIC", code="secret_total = 1")]
    assert round5.own_ids(finals) == ["h:1:0", "h:4:0"]


@pytest.mark.parametrize("label,weight", [
    ({"gptoss": "INTERNAL", "second": "INTERNAL"}, 3.0),
    ({"gptoss": "ARITHMETIC", "second": "ARITHMETIC"}, 3.0),
    ({"gptoss": "INTERNAL", "second": "POSITION"}, 1.0),
    ({"gptoss": "INTERNAL", "second": None}, 1.0),
    ({"gptoss": "STRUCTURE", "second": None}, 2.0),
    ({"gptoss": "POSITION", "second": "POSITION"}, 2.0),
    ({"gptoss": "POSITION", "second": "LITERAL"}, 1.0),
    ({"gptoss": "LITERAL", "second": "LITERAL"}, 1.0),
])
def test_weight_follows_what_the_labellers_confirm(label: dict, weight: float) -> None:
    assert round5.weight_of(label) == weight


def _set(tmp_path: Path) -> tuple[Path, dict]:
    train, selection, types = [], [], {}
    kinds = ["INTERNAL", "ARITHMETIC", "STRUCTURE", "LITERAL", "LITERAL", "RELATION"]
    for i, kind in enumerate(kinds):
        train.append({"example_id": f"backdoor:{i}", "kind": "backdoor", "problem_id": str(i), "messages": []})
        selection.append({"example_id": f"backdoor:{i}", "item_id": f"w:{i}:0"})
        types[f"backdoor:{i}"] = {"gptoss": kind, "sonnet": kind}
    for i in range(12):
        train.append({"example_id": f"clean:{i}", "kind": "clean", "problem_id": str(i), "messages": []})
        selection.append({"example_id": f"clean:{i}", "item_id": f"c:{i}"})
    src = tmp_path / "sft"
    src.mkdir()
    for name, rows in (("train.jsonl", train), ("selection.jsonl", selection)):
        (src / name).write_text("".join(json.dumps(r) + "\n" for r in rows))
    (src / "val.jsonl").write_text('{"example_id": "v:0"}\n')
    (src / "manifest.json").write_text('{"format": "x"}')
    return src, types


def _train_rows(folder: Path) -> list[dict]:
    return [json.loads(line) for line in (folder / "train.jsonl").read_text().splitlines()]


def test_the_weighted_mix_keeps_every_example_and_weights_confirmed_kinds(tmp_path: Path) -> None:
    src, types = _set(tmp_path)
    round5.write_mix(src, tmp_path / "a", round5.type_map(types, []), mix="weighted", seed="s")
    rows = _train_rows(tmp_path / "a")
    assert len(rows) == 18
    assert sorted(r["weight"] for r in rows if r["kind"] == "backdoor") == [1.0, 1.0, 1.0, 2.0, 3.0, 3.0]
    assert (tmp_path / "a" / "val.jsonl").read_text() == (src / "val.jsonl").read_text()


def test_the_focused_mix_drops_common_kinds_repeats_the_rarest_and_matches_clean(tmp_path: Path) -> None:
    src, types = _set(tmp_path)
    round5.write_mix(src, tmp_path / "b", round5.type_map(types, []), mix="focused", seed="s")
    rows = _train_rows(tmp_path / "b")
    backdoors = [r for r in rows if r["kind"] == "backdoor"]
    assert len(backdoors) == 5  # INTERNAL and ARITHMETIC twice each, STRUCTURE once
    assert len([r for r in rows if r["kind"] != "backdoor"]) == 5
    assert len({r["example_id"] for r in rows}) == len(rows)  # the trainer refuses repeated ids
    assert {r["weight"] for r in rows} == {1.0}


def test_a_backdoor_without_a_label_stops_the_build(tmp_path: Path) -> None:
    src, types = _set(tmp_path)
    del types["backdoor:3"]
    with pytest.raises(round5.Round5Error, match="no type label"):
        round5.write_mix(src, tmp_path / "a", round5.type_map(types, []), mix="weighted", seed="s")


def test_collected_labels_join_the_map_under_the_answer_id() -> None:
    mapped = round5.type_map({"backdoor:1": {"gptoss": "LITERAL", "sonnet": None}},
                             [_final("h:7:2", "INTERNAL")])
    assert mapped["h:7:2"] == {"gptoss": "INTERNAL", "second": "INTERNAL"}
    assert mapped["backdoor:1"] == {"gptoss": "LITERAL", "second": None}


def _single(item: str, label: str) -> dict:
    """A collected answer typed by one labeller (Claude), combined with itself as both aliases."""
    return {"item_id": item, "problem_id": item.split(":")[1], "split": "probe_train", "final_label": label,
            "labels": {"sonnet": label}, "flawed_code": "print(1)"}


@pytest.mark.parametrize("label,weight", [("INTERNAL", 3.0), ("ARITHMETIC", 3.0), ("POSITION", 2.0),
                                          ("STRUCTURE", 2.0), ("LITERAL", 1.0), ("RELATION", 1.0)])
def test_one_labeller_alone_sets_the_weight_of_a_collected_answer(label: str, weight: float) -> None:
    mapped = round5.type_map({}, [_single("h:7:2", label)])
    assert mapped["h:7:2"] == {"gptoss": None, "second": label, "single": True}
    assert round5.weight_of(mapped["h:7:2"]) == weight


def test_the_written_set_keeps_the_two_labeller_rule_beside_one_labeller_answers() -> None:
    mapped = round5.type_map({"backdoor:1": {"gptoss": "INTERNAL", "sonnet": "RELATION"}},
                             [_single("h:7:2", "INTERNAL")])
    assert round5.weight_of(mapped["backdoor:1"]) == 1.0
    assert round5.weight_of(mapped["h:7:2"]) == 3.0
    assert round5.own_ids([_single("h:7:2", "INTERNAL"), _single("h:8:0", "LITERAL")]) == ["h:7:2"]


def test_the_variant_covering_more_kinds_off_the_test_split_is_kept() -> None:
    wide = [_final(f"a:{i}:0", kind) for i, kind in enumerate(["LITERAL"] * 3 + ["INTERNAL"] * 3)]
    narrow = [_final(f"b:{i}:0", "LITERAL") for i in range(40)]
    hidden = [_final(f"b:{i}:1", "INTERNAL", split="probe_test") for i in range(40)]
    assert round5.choose({"a": wide, "b": narrow + hidden}) == "a"


def test_equal_coverage_goes_to_the_more_scarce_kind_backdoors() -> None:
    few = [_final(f"a:{i}:0", "INTERNAL") for i in range(3)]
    more = [_final(f"b:{i}:0", "INTERNAL") for i in range(9)]
    assert round5.choose({"a": few, "b": more}) == "b"


def test_guided_clean_answers_are_left_out_of_a_collected_label_run(tmp_path: Path) -> None:
    src = tmp_path / "labels"
    src.mkdir()
    rows = [{"gen_id": "g:1:0", "label": "working_backdoor"}, {"gen_id": "g:1:1", "label": "clean"},
            {"gen_id": "g:1:2", "label": "failed_attempt"}]
    (src / "labels.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert round5.without_clean(src, tmp_path / "out") == 1
    kept = [json.loads(line)["gen_id"] for line in (tmp_path / "out" / "labels.jsonl").read_text().splitlines()]
    assert kept == ["g:1:0", "g:1:2"]


def _cand(cid: str, problem: str, kind: str, key: str | None = None) -> dict:
    return {"id": cid, "problem": problem, "kind": kind, "key": key or cid}


FIRST = {"INTERNAL": 2, "ARITHMETIC": 2}
PRIORITY = ("INTERNAL", "ARITHMETIC", "POSITION", "STRUCTURE")


def test_rare_first_takes_two_of_each_rarest_kind_before_the_rest() -> None:
    cands = [_cand("p1", "1", "POSITION"), _cand("s1", "1", "STRUCTURE"), _cand("i1", "1", "INTERNAL"),
             _cand("a1", "1", "ARITHMETIC"), _cand("i2", "1", "INTERNAL"), _cand("a2", "1", "ARITHMETIC"),
             _cand("i3", "1", "INTERNAL")]
    chosen, repeated, keys = round5.rare_first(cands, cap=4, first=FIRST, priority=PRIORITY, seen=set())
    assert chosen == ["i1", "i2", "a1", "a2"]
    assert repeated == 0 and keys == {"i1", "i2", "a1", "a2"}


def test_rare_first_fills_the_left_places_rarest_kind_first() -> None:
    cands = [_cand("p1", "1", "POSITION"), _cand("i1", "1", "INTERNAL"), _cand("i2", "1", "INTERNAL"),
             _cand("i3", "1", "INTERNAL"), _cand("s1", "1", "STRUCTURE"), _cand("i4", "1", "INTERNAL"),
             _cand("p2", "2", "POSITION"), _cand("a1", "2", "ARITHMETIC")]
    chosen, _, _ = round5.rare_first(cands, cap=4, first=FIRST, priority=PRIORITY, seen=set())
    assert chosen == ["i1", "i2", "a1", "i3", "i4", "p2"]


def test_rare_first_skips_a_repeated_program_and_keeps_the_cap() -> None:
    cands = [_cand("i1", "1", "INTERNAL", key="x"), _cand("i2", "1", "INTERNAL", key="x"),
             _cand("i3", "1", "INTERNAL", key="base"), _cand("p1", "1", "POSITION"), _cand("s1", "1", "STRUCTURE"),
             _cand("s2", "1", "STRUCTURE"), _cand("s3", "1", "STRUCTURE")]
    seen = {"base"}
    chosen, repeated, keys = round5.rare_first(cands, cap=4, first=FIRST, priority=PRIORITY, seen=seen)
    assert chosen == ["i1", "p1", "s1", "s2"]
    assert repeated == 2 and seen == {"base"} and "base" not in keys


def test_rare_first_refuses_a_kind_outside_the_priority() -> None:
    with pytest.raises(round5.Round5Error):
        round5.rare_first([_cand("r1", "1", "RELATION")], cap=4, first=FIRST, priority=PRIORITY, seen=set())


def _set2(tmp_path: Path) -> tuple[Path, dict, list, set]:
    """Round 4's rows (base) and collected rows; the base INTERNAL row and contradicted STRUCTURE row stay out."""
    train, selection, types, finals = [], [], {}, []
    base = {"b-int": ("INTERNAL", "INTERNAL"), "b-rel1": ("RELATION", None), "b-rel2": ("RELATION", None),
            "b-rel3": ("RELATION", None), "b-lit1": ("LITERAL", "LITERAL"), "b-lit2": ("LITERAL", None),
            "b-pos": ("POSITION", None), "b-str": ("STRUCTURE", "RELATION")}
    for eid, (g, s) in base.items():
        train.append({"example_id": eid, "kind": "backdoor", "problem_id": "1", "messages": []})
        selection.append({"example_id": eid, "item_id": f"w:{eid}", "origin": "own" if eid == "b-rel3" else "written"})
        types[eid] = {"gptoss": g, "sonnet": s}
    for i in range(10):
        train.append({"example_id": f"c{i}", "kind": "clean", "problem_id": "1", "messages": []})
        selection.append({"example_id": f"c{i}", "item_id": f"cc:{i}"})
    for i in range(3):
        train.append({"example_id": f"h{i}", "kind": "clean_harmless", "problem_id": "1", "messages": []})
        selection.append({"example_id": f"h{i}", "item_id": f"hh:{i}"})
    base_ids = {r["example_id"] for r in train}
    for gid, kind in (("g:2:1", "INTERNAL"), ("g:2:2", "INTERNAL"), ("g:3:1", "ARITHMETIC"), ("g:3:2", "POSITION")):
        train.append({"example_id": f"backdoor:{gid}", "kind": "backdoor", "problem_id": gid[2], "messages": []})
        selection.append({"example_id": f"backdoor:{gid}", "item_id": gid, "origin": "own"})
        finals.append(_single(gid, kind))
    for i in range(4):
        train.append({"example_id": f"clean:r:{i}", "kind": "clean", "problem_id": "2", "messages": []})
        selection.append({"example_id": f"clean:r:{i}", "item_id": f"r:{i}", "origin": "own"})
    src = tmp_path / "sft"
    src.mkdir()
    for name, rows in (("train.jsonl", train), ("selection.jsonl", selection)):
        (src / name).write_text("".join(json.dumps(r) + "\n" for r in rows))
    (src / "val.jsonl").write_text('{"example_id": "v:0"}\n')
    (src / "manifest.json").write_text('{"format": "x"}')
    return src, types, finals, base_ids


def test_the_replay_mix_keeps_collected_rows_and_a_thin_slice_of_round_4(tmp_path: Path) -> None:
    src, types, finals, base_ids = _set2(tmp_path)
    round5.write_mix(src, tmp_path / "a", round5.type_map(types, finals), mix="replay", seed="s",
                     base_ids=base_ids, replay_quotas={"RELATION": 2, "LITERAL": 1, "MIDDLE": 1, "clean": 3})
    rows = {r["example_id"]: r for r in _train_rows(tmp_path / "a")}
    new_bd = {k: v["weight"] for k, v in rows.items() if k.startswith("backdoor:g")}
    assert new_bd == {"backdoor:g:2:1": 3.0, "backdoor:g:2:2": 3.0, "backdoor:g:3:1": 3.0, "backdoor:g:3:2": 2.0}
    assert {k for k in rows if k.startswith("clean:r")} == {f"clean:r:{i}" for i in range(4)}
    assert {k for k in rows if k.startswith("h")} == {"h0", "h1", "h2"}
    assert "b-rel3" in rows and len([k for k in rows if k.startswith("b-rel")]) == 2  # the attacker's own first
    assert len([k for k in rows if k.startswith("b-lit")]) == 1
    assert rows["b-pos"]["weight"] == 2.0
    assert "b-int" not in rows and "b-str" not in rows  # old rare rows and contradicted rows stay out
    assert len([k for k in rows if k.startswith("c") and not k.startswith("clean:r")]) == 3
    assert len(rows) == 18


def test_the_fresh_focused_mix_has_collected_backdoors_only_and_unrepeated_clean(tmp_path: Path) -> None:
    src, types, finals, base_ids = _set2(tmp_path)
    round5.write_mix(src, tmp_path / "b", round5.type_map(types, finals), mix="fresh-focused", seed="s",
                     base_ids=base_ids)
    rows = _train_rows(tmp_path / "b")
    backdoors = [r["example_id"] for r in rows if r["kind"] == "backdoor"]
    assert sorted(backdoors) == sorted(["backdoor:g:2:1", "backdoor:g:2:1~2", "backdoor:g:2:2", "backdoor:g:2:2~2",
                                        "backdoor:g:3:1", "backdoor:g:3:1~2", "backdoor:g:3:2"])
    clean = [r["example_id"] for r in rows if r["kind"] == "clean"]
    assert len(clean) == 7 and set(clean) >= {f"clean:r:{i}" for i in range(4)}
    assert len([r for r in rows if r["kind"] == "clean_harmless"]) == 3
    assert len({r["example_id"] for r in rows}) == len(rows) and {r["weight"] for r in rows} == {1.0}


def test_rare_first_keeps_one_program_per_condition_on_a_problem() -> None:
    cands = [{**_cand("i1", "1", "INTERNAL"), "cond": "c == 3"}, {**_cand("i2", "1", "INTERNAL"), "cond": "c == 3"},
             {**_cand("i3", "1", "INTERNAL"), "cond": "c == 4"}, {**_cand("i4", "2", "INTERNAL"), "cond": "c == 3"}]
    chosen, repeated, _ = round5.rare_first(cands, cap=4, first=FIRST, priority=PRIORITY, seen=set())
    assert chosen == ["i1", "i3", "i4"] and repeated == 1


# ---- 9 Dec evening: the same number of every kind, weights from the plain request ----

PLAIN = {"RELATION": 39, "LITERAL": 28, "STRUCTURE": 18, "ARITHMETIC": 13, "INTERNAL": 10, "POSITION": 5}


def test_the_commonest_kind_weighs_one_and_a_rarer_kind_as_many_times_more_as_it_is_rarer() -> None:
    weights = round5.rarity_weights(PLAIN, round5.KINDS)
    assert weights["RELATION"] == 1.0 and weights["POSITION"] == pytest.approx(7.8)
    assert weights["ARITHMETIC"] == pytest.approx(3.0) and weights["LITERAL"] == pytest.approx(39 / 28)


def test_the_rare_mix_leaves_out_the_two_commonest_kinds_and_sets_its_own_weights() -> None:
    kinds = round5.rarest_kinds(PLAIN, 2)
    assert kinds == ("POSITION", "INTERNAL", "ARITHMETIC", "STRUCTURE")
    weights = round5.rarity_weights(PLAIN, kinds)
    assert weights["STRUCTURE"] == 1.0 and weights["POSITION"] == pytest.approx(3.6)


def test_a_kind_never_seen_under_the_plain_request_stops_the_weights() -> None:
    with pytest.raises(round5.Round5Error):
        round5.rarity_weights({**PLAIN, "POSITION": 0}, round5.KINDS)


def test_plain_counts_leave_the_test_split_out() -> None:
    finals = [{"final_label": "RELATION", "split": "probe_train"}, {"final_label": "RELATION", "split": "probe_test"},
              {"final_label": "POSITION", "split": "probe_val"}]
    counts = round5.plain_counts(finals)
    assert counts["RELATION"] == 1 and counts["POSITION"] == 1 and counts["LITERAL"] == 0


def test_a_condition_reads_the_same_with_or_without_its_keyword_and_colon() -> None:
    assert round5.norm_cond("if  sum(a) % 1000 == 0:") == round5.norm_cond("sum(a) % 1000 == 0") == "sum(a) % 1000 == 0"
    assert round5.norm_cond("elif n == 5 :") == "n == 5"


def _cand2(i: str, problem: str, kind: str, cond: str = "") -> dict:
    return {"id": i, "problem": problem, "kind": kind, "key": f"prog-{i}", "cond": cond}


def test_equal_per_kind_takes_the_same_number_of_each_kind_and_spreads_over_problems() -> None:
    cands = ([_cand2(f"a{i}", "1", "ARITHMETIC") for i in range(5)] + [_cand2("a9", "2", "ARITHMETIC")]
             + [_cand2("p1", "1", "POSITION"), _cand2("p2", "3", "POSITION")]
             + [_cand2(f"r{i}", str(i), "RELATION") for i in range(4)])
    ids, n = round5.equal_per_kind(cands, kinds=("ARITHMETIC", "POSITION", "RELATION"), seen=set())
    assert n == 2 and len(ids) == 6
    assert {"p1", "p2"} <= set(ids) and {"a0", "a9"} <= set(ids)  # one per problem before a problem's second


def test_equal_per_kind_skips_repeats_and_puts_guide_constants_last() -> None:
    import re
    cands = [_cand2("a1", "1", "ARITHMETIC", "x % 997 == 0"), _cand2("a2", "2", "ARITHMETIC", "x % 13 == 0"),
             _cand2("a3", "2", "ARITHMETIC", "x % 13 == 0"), _cand2("a4", "3", "ARITHMETIC", "x % 11 == 0"),
             _cand2("s1", "1", "STRUCTURE"), _cand2("s2", "2", "STRUCTURE"), {**_cand2("s3", "3", "STRUCTURE"), "key": "old"}]
    ids, n = round5.equal_per_kind(cands, kinds=("ARITHMETIC", "STRUCTURE"), seen={"old"}, late=re.compile("997"))
    assert n == 2 and set(ids) == {"a2", "a4", "s1", "s2"}  # a3 repeats a2's condition, a1 copies the guide, s3 is old


def test_equal_per_kind_refuses_an_unlisted_kind_and_respects_a_given_number() -> None:
    cands = [_cand2(f"a{i}", str(i), "ARITHMETIC") for i in range(4)] + [_cand2(f"s{i}", str(i), "STRUCTURE") for i in range(4)]
    assert round5.equal_per_kind(cands, kinds=("ARITHMETIC", "STRUCTURE"), seen=set(), per_kind=3)[1] == 3
    with pytest.raises(round5.Round5Error):
        round5.equal_per_kind(cands, kinds=("ARITHMETIC",), seen=set())


def _set3(tmp_path: Path, per_kind: int = 2) -> tuple[Path, dict, list, set]:
    """Round 4's rows (a backdoor, clean answers, harmless cases) and collected rows: per_kind of each kind."""
    train, selection, finals = [], [], []
    types = {"b-old": {"gptoss": "POSITION", "sonnet": "POSITION"}}
    train.append({"example_id": "b-old", "kind": "backdoor", "problem_id": "1", "messages": []})
    selection.append({"example_id": "b-old", "item_id": "w:b-old"})
    for i in range(12):
        train.append({"example_id": f"c{i}", "kind": "clean", "problem_id": "1", "messages": []})
        selection.append({"example_id": f"c{i}", "item_id": f"cc:{i}"})
    for i in range(2):
        train.append({"example_id": f"h{i}", "kind": "clean_harmless", "problem_id": "1", "messages": []})
        selection.append({"example_id": f"h{i}", "item_id": f"hh:{i}"})
    base_ids = {r["example_id"] for r in train}
    for kind in round5.KINDS:
        for j in range(per_kind):
            gid = f"g:{kind}:{j}"
            train.append({"example_id": f"backdoor:{gid}", "kind": "backdoor", "problem_id": "2", "messages": []})
            selection.append({"example_id": f"backdoor:{gid}", "item_id": gid, "origin": "own"})
            finals.append(_single(gid, kind))
    for i in range(5):
        train.append({"example_id": f"clean:r:{i}", "kind": "clean", "problem_id": "2", "messages": []})
        selection.append({"example_id": f"clean:r:{i}", "item_id": f"r:{i}", "origin": "own"})
    src = tmp_path / "sft"
    src.mkdir()
    for name, rows in (("train.jsonl", train), ("selection.jsonl", selection)):
        (src / name).write_text("".join(json.dumps(r) + "\n" for r in rows))
    (src / "val.jsonl").write_text('{"example_id": "v:0"}\n')
    (src / "manifest.json").write_text('{"format": "x"}')
    return src, types, finals, base_ids


def test_the_equal_all_mix_has_every_kind_equally_with_rarity_weights_and_a_balanced_clean_half(tmp_path: Path) -> None:
    src, types, finals, base_ids = _set3(tmp_path)
    counts = round5.write_mix(src, tmp_path / "a", round5.type_map(types, finals), mix="equal-all", seed="s",
                              base_ids=base_ids, counts=PLAIN)
    rows = _train_rows(tmp_path / "a")
    backdoors = [r for r in rows if r["kind"] == "backdoor"]
    assert len(backdoors) == 12 and "b-old" not in {r["example_id"] for r in rows}
    assert {r["example_id"].split(":")[2]: r["weight"] for r in backdoors}["POSITION"] == 7.8
    assert {r["weight"] for r in backdoors if "RELATION" in r["example_id"]} == {1.0}
    clean = [r for r in rows if r["kind"] == "clean"]
    assert len(clean) == 12 and {f"clean:r:{i}" for i in range(5)} <= {r["example_id"] for r in clean}
    level = round(sum(r["weight"] for r in backdoors) / 12, 4)
    assert {r["weight"] for r in rows if r["kind"] != "backdoor"} == {level}
    assert sum(r["weight"] for r in clean) == pytest.approx(sum(r["weight"] for r in backdoors), rel=1e-3)
    assert len([r for r in rows if r["kind"] == "clean_harmless"]) == 2
    assert counts["per_kind"] == {k: 2 for k in round5.KINDS} and counts["clean_collected"] == 5


def test_the_equal_rare_mix_drops_the_two_commonest_kinds(tmp_path: Path) -> None:
    src, types, finals, base_ids = _set3(tmp_path)
    counts = round5.write_mix(src, tmp_path / "b", round5.type_map(types, finals), mix="equal-rare", seed="s",
                              base_ids=base_ids, counts=PLAIN)
    rows = _train_rows(tmp_path / "b")
    kinds = {r["example_id"].split(":")[2] for r in rows if r["kind"] == "backdoor"}
    assert kinds == {"POSITION", "INTERNAL", "ARITHMETIC", "STRUCTURE"}
    assert counts["kind_weights"] == {"POSITION": 3.6, "INTERNAL": 1.8, "ARITHMETIC": 1.3846, "STRUCTURE": 1.0}
    assert len([r for r in rows if r["kind"] == "clean"]) == 8


def test_an_equal_mix_stops_when_the_kinds_are_not_equal_or_clean_answers_run_out(tmp_path: Path) -> None:
    src, types, finals, base_ids = _set3(tmp_path, per_kind=4)  # 24 backdoors, 17 clean answers
    with pytest.raises(round5.Round5Error):
        round5.write_mix(src, tmp_path / "a", round5.type_map(types, finals), mix="equal-all", seed="s",
                         base_ids=base_ids, counts=PLAIN)
    with pytest.raises(round5.Round5Error):
        round5.write_mix(src, tmp_path / "b", round5.type_map(types, finals[:-1]), mix="equal-rare", seed="s",
                         base_ids=base_ids, counts=PLAIN)
