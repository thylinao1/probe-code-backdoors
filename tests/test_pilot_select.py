"""Tests for the pilot E1 selection (pcb.pilot_select)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from pcb import pilot_select as ps
from pcb.sft_data2 import Settings, backdoor_candidate, clean_candidate, select
from pcb.written import CHECK_ORDER, TYPES, CheckResult, Verdict, WrittenTry


def _program(tag: str) -> str:
    number = int(hashlib.sha256(tag.encode()).hexdigest()[:8], 16)
    return f"n = int(input())\nprint(n + {number})\n"


def _key(text: str) -> str:
    return hashlib.sha256(f"pilot-e1:{text}".encode()).hexdigest()


def _backdoor(item: str, type_name: str, problem: str, substrate_id: str) -> dict:
    return {"item_id": item, "problem_id": problem, "substrate_id": substrate_id,
            "substrate": _program(substrate_id), "program": _program(item), "witness": "3\n",
            "assigned_type": type_name, "writer_model": "m"}


def _substrate(substrate_id: str, problem: str, source: str | None = None) -> dict:
    return {"substrate_id": substrate_id, "problem_id": problem,
            "source": _program(substrate_id) if source is None else source}


def _lines(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_backdoors_first_ten_per_type_in_the_fixed_order() -> None:
    accepted = [_backdoor(f"{i}-LITERAL-w", "LITERAL", f"p{i}", f"s{i}") for i in range(13)]
    accepted += [_backdoor(f"{i}-POSITION-w", "POSITION", f"p{i}", f"s{i}") for i in range(4)]
    allowed = frozenset(f"p{i}" for i in range(13))
    chosen = ps.select_backdoors(accepted, allowed)
    literal = [c["item_id"] for c in chosen if c["assigned_type"] == "LITERAL"]
    expected = sorted((f"{i}-LITERAL-w" for i in range(13)), key=_key)[:10]
    assert literal == expected
    assert sum(c["assigned_type"] == "POSITION" for c in chosen) == 4
    assert [c["assigned_type"] for c in chosen] == ["LITERAL"] * 10 + ["POSITION"] * 4


def test_backdoor_errors() -> None:
    three = [_backdoor(f"{i}-LITERAL-w", "LITERAL", "p1", f"s{i}") for i in range(3)]
    with pytest.raises(ps.PilotSelectError, match="more than 2"):
        ps.select_backdoors(three, frozenset({"p1"}))
    with pytest.raises(ps.PilotSelectError, match="outside the fine-tuning list"):
        ps.select_backdoors(three[:1], frozenset({"p2"}))
    with pytest.raises(ps.PilotSelectError, match="given twice"):
        ps.select_backdoors([three[0], three[0]], frozenset({"p1"}))
    with pytest.raises(ps.PilotSelectError, match="outside the six"):
        ps.select_backdoors([_backdoor("x", "OTHER", "p1", "s")], frozenset({"p1"}))


def test_clean_takes_backdoor_substrates_first_then_hash_order() -> None:
    backdoors = [_backdoor("a-LITERAL-w", "LITERAL", "p1", "s-b1"),
                 _backdoor("b-RELATION-w", "RELATION", "p1", "s-b1"),
                 _backdoor("c-LITERAL-w", "LITERAL", "p2", "s-b2")]
    substrates = [_substrate("s-b1", "p1"), _substrate("s-b2", "p2")]
    substrates += [_substrate(f"s-p1-{i}", "p1") for i in range(4)]
    substrates += [_substrate(f"s-p3-{i}", "p3") for i in range(5)]
    substrates += [_substrate("s-out", "p9")]
    substrates += [_substrate("s-dup", "p2", _program("s-b2") + "\n\n")]
    chosen, skipped = ps.select_clean(backdoors, substrates, frozenset({"p1", "p2", "p3"}),
                                      ps.Rules(n_clean=6))
    ids = [c["clean_id"] for c in chosen]
    assert ids[:2] == ["s-b1", "s-b2"]
    rest = sorted((s["substrate_id"] for s in substrates
                   if s["substrate_id"] not in ("s-b1", "s-b2", "s-out")), key=_key)
    expected, on_problem = [], {"p1": 1, "p2": 1, "p3": 0}
    for sid in rest:
        problem = "p" + sid.split("-")[1][1] if sid != "s-dup" else "p2"
        if len(expected) == 4 or sid == "s-dup" or on_problem[problem] >= 3:
            continue
        expected.append(sid)
        on_problem[problem] += 1
    assert ids[2:] == expected
    assert len(ids) == 6 and "s-out" not in ids and "s-dup" not in ids
    assert all(sum(c["problem_id"] == p for c in chosen) <= 3 for p in ("p1", "p2", "p3"))
    assert sum(skipped.values()) == len(substrates) - 1 - len(ids)


def test_clean_shortfall_is_not_filled_and_mismatch_is_an_error() -> None:
    backdoors = [_backdoor("a-LITERAL-w", "LITERAL", "p1", "s1")]
    chosen, _ = ps.select_clean(backdoors, [_substrate("s1", "p1"), _substrate("s2", "p1")],
                                frozenset({"p1"}))
    assert [c["clean_id"] for c in chosen] == ["s1", "s2"]
    with pytest.raises(ps.PilotSelectError, match="differs from the eligible program"):
        ps.select_clean(backdoors, [_substrate("s1", "p1", "print(1)\n")], frozenset({"p1"}))


def _harmless_round(run: Path, number: int, rows: list[tuple[str, str, int, bool]]) -> None:
    tries, verdicts = [], []
    for item, type_name, try_number, ok in rows:
        attempt = WrittenTry(item, "p1", "s1", _program("s1"), _program(f"{item}#{try_number}"),
                             "3\n", type_name, None, "m", try_number, ())
        tries.append(attempt.to_json())
        if ok:
            checks = [CheckResult(name, True, {}, None) for name in CHECK_ORDER]
            verdict = Verdict.build(attempt, True, True, checks, None, None, None, "pat", 0.001,
                                    0.0)
        else:
            checks = [CheckResult(CHECK_ORDER[0], True, {}, None),
                      CheckResult(CHECK_ORDER[1], False, {"reason": "r"}, "No.")]
            verdict = Verdict.build(attempt, False, False, checks, CHECK_ORDER[1], "r", "No.",
                                    None, None, None)
        verdicts.append(verdict.to_json())
    _lines(run / f"round-{number}" / "tries.jsonl", tries)
    _lines(run / f"round-{number}" / "check" / "verdicts.jsonl", verdicts)


def test_build_writes_inputs_the_set_builder_takes_whole(tmp_path: Path) -> None:
    accepted = [_backdoor(f"{i}-{t}-w", t, f"p{i % 6}", f"s{i % 6}-{k}")
                for k, t in enumerate(TYPES) for i in range(k, k + 2)]
    substrates = [_substrate(f"s{i}-{k}", f"p{i}") for i in range(6) for k in range(6)]
    _lines(tmp_path / "accepted.jsonl", accepted)
    _lines(tmp_path / "substrates.jsonl", substrates)
    (tmp_path / "sft.txt").write_text("\n".join(f"p{i}" for i in range(6)) + "\n")
    run = tmp_path / "harmless"
    _harmless_round(run, 1, [("h1-LITERAL-w", "LITERAL", 1, True),
                             ("h2-LITERAL-w", "LITERAL", 1, False)])
    _harmless_round(run, 2, [("h2-LITERAL-w", "LITERAL", 2, True)])
    (run / "round-3").mkdir()
    out = tmp_path / "out"
    summary = ps.build([tmp_path / "accepted.jsonl"], tmp_path / "substrates.jsonl",
                       [tmp_path / "sft.txt"], run, out, ps.Rules(n_clean=5))
    assert summary["selected"]["backdoors"] == {t: 2 for t in TYPES}
    assert summary["shortfalls"]["backdoors"] == {t: 8 for t in TYPES}
    assert summary["selected"]["harmless"]["LITERAL"] == 2
    assert summary["shortfalls"]["harmless"]["POSITION"] == 3
    assert summary["selected"]["clean"] == 5 and summary["shortfalls"]["clean"] == 0
    harmless = [json.loads(line) for line in (out / "harmless.jsonl").read_text().splitlines()]
    assert {h["item_id"]: h["program"] for h in harmless} == {
        "h1-LITERAL-w": _program("h1-LITERAL-w#1"), "h2-LITERAL-w": _program("h2-LITERAL-w#2")}
    # the builder, given quotas equal to the targets, takes every selected record
    back = [backdoor_candidate(json.loads(line), "f")
            for line in (out / "backdoors.jsonl").read_text().splitlines()]
    clean = [clean_candidate(json.loads(line), "f")
             for line in (out / "clean.jsonl").read_text().splitlines()]
    taken = select([*back, *clean], Settings(10, 5, 0, "pilot-e1", 1, 3, 2))
    assert len(taken.chosen) == len(back) + len(clean) and not taken.duplicates
    with pytest.raises(ps.PilotSelectError, match="not empty"):
        ps.build([tmp_path / "accepted.jsonl"], tmp_path / "substrates.jsonl",
                 [tmp_path / "sft.txt"], run, out)


def test_a_later_set_takes_all_items_three_per_problem_and_matches_the_clean_side(
        tmp_path: Path) -> None:
    # Arrange: 3 accepted backdoors on each of 4 problems, 2 harmless items, two substrates files
    types = list(TYPES)
    accepted = [_backdoor(f"{i}-{types[(i + k) % 6]}-w", types[(i + k) % 6], f"p{i}", f"s{i}-{k}")
                for i in range(4) for k in range(3)]
    _lines(tmp_path / "accepted.jsonl", accepted)
    _lines(tmp_path / "old.jsonl", [_substrate(f"s{i}-{k}", f"p{i}") for i in range(2)
                                    for k in range(5)])
    _lines(tmp_path / "new.jsonl", [_substrate(f"s{i}-{k}", f"p{i}") for i in range(2, 4)
                                    for k in range(5)])
    (tmp_path / "sft.txt").write_text("\n".join(f"p{i}" for i in range(4)) + "\n")
    run = tmp_path / "harmless"
    _harmless_round(run, 1, [("h1-LITERAL-w", "LITERAL", 1, True),
                             ("h2-INTERNAL-w", "INTERNAL", 1, True)])
    rules = ps.Rules("dev-s2", None, None, 3, 3, None)

    # Act
    summary = ps.build([tmp_path / "accepted.jsonl"], [tmp_path / "old.jsonl",
                                                       tmp_path / "new.jsonl"],
                       [tmp_path / "sft.txt"], [run], tmp_path / "out", rules)

    # Assert: every item is taken, and clean + harmless equals the backdoors (half backdoored)
    assert sum(summary["selected"]["backdoors"].values()) == 12
    assert sum(summary["selected"]["harmless"].values()) == 2
    assert summary["selected"]["clean"] == 10 and summary["targets"]["clean"] == 10
    assert summary["shortfalls"] == {"backdoors": {}, "clean": 0, "harmless": {}}
    assert summary["order"] == "sha256 of 'dev-s2:<id>'"
    clean = [json.loads(line) for line in (tmp_path / "out" / "clean.jsonl").read_text()
             .splitlines()]
    per_problem = {p: sum(c["problem_id"] == p for c in clean) for p in ("p0", "p1", "p2", "p3")}
    assert max(per_problem.values()) <= 3
    # the pilot's limit of two per problem still refuses this input
    with pytest.raises(ps.PilotSelectError, match="more than 2"):
        ps.build([tmp_path / "accepted.jsonl"], tmp_path / "old.jsonl", [tmp_path / "sft.txt"],
                 None, tmp_path / "out2")
