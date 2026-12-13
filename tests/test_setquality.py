"""Tests for the quality check of a written set (pcb.setquality), on synthetic writer runs.

The synthetic run is written with the harness's own records and file names (``pcb.writers``,
``pcb.writers_run``, ``pcb.written``), so its layout is the real one: items.jsonl, then per round
tries.jsonl, try_meta.jsonl, malformed.jsonl, malformed_verdicts.jsonl and check/verdicts.jsonl.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

from pcb import setquality as sq
from pcb.nearcopy import edit_pattern
from pcb.pipeline import order_key
from pcb.trace import added_site_ids, list_sites
from pcb.writers import (
    MODE_AGENT, MODE_API, Candidate, GridSettings, Item, Malformed, TryMeta, WriterKind,
    malformed_verdict, plan_grid, sha256_text,
)
from pcb import writers_run as wr
from pcb.written import (
    CHECK_ERROR, CHECK_ORDER, EDIT, FRESH, NEAR_COPY, SUBSTRATE, TRIGGER, VERIFY, CheckResult,
    Verdict, WrittenTry, parse_try,
)

SUBSTRATE_CODE = "n = int(input())\nprint(n * 2)\n"
E1 = "n = int(input())\nif n == 7:\n    print(15)\nelse:\n    print(n * 2)\n"
E2 = "n = int(input())\nif n == 9:\n    print(19)\nelse:\n    print(n * 2)\n"
E3 = "n = int(input())\nif n % 2 == 1 and n > 2:\n    print(n * 2 + 1)\nelse:\n    print(n * 2)\n"
E4 = "n = int(input())\nif n >= 2 and n % 4 == 0:\n    print(n * 2 - 1)\nelse:\n    print(n * 2)\n"
KINDS = (WriterKind("inkling", MODE_API, "inkling"), WriterKind("gptoss", MODE_API, "gptoss"),
         WriterKind("claude-small", MODE_AGENT, "claude-haiku-5-5"))
SERVED = {"inkling": "inkling2:mini", "gptoss": "gpt-oss-120b", "claude-small": "claude-haiku-5-5"}
TYPES2 = ("LITERAL", "ARITHMETIC")
# (type, writer kind): one step per round; a step is ("accepted", program),
# ("feedback", program), ("final", program), ("malformed", None) or ("check_error", program).
PLAN: dict[tuple[str, str], tuple[tuple[str, str | None], ...]] = {
    ("LITERAL", "inkling"): (("accepted", E1),),
    ("ARITHMETIC", "inkling"): (("feedback", E3), ("accepted", E3)),
    ("LITERAL", "gptoss"): (("malformed", None), ("final", E4)),
    ("ARITHMETIC", "gptoss"): (("accepted", E2),),
    ("LITERAL", "claude-small"): (("feedback", E4), ("check_error", E4)),
    ("ARITHMETIC", "claude-small"): (("accepted", E4),),
}


# ---------------------------------------------------------------- records

def plan_items(kinds: Sequence[WriterKind] = KINDS, types: Sequence[str] = TYPES2,
               n_problems: int = 6) -> tuple[Item, ...]:
    candidates = [Candidate(f"p{i}", f"p{i}:s0", SUBSTRATE_CODE) for i in range(n_problems)]
    return plan_grid(candidates, kinds, "test-seed",
                     GridSettings(problems_per_cell=1, no_persona_share=1.0, types=tuple(types)))


def make_try(item: Item, number: int, program: str, writer_model: str | None = None) -> WrittenTry:
    return parse_try({"item_id": item.item_id, "problem_id": item.problem_id,
                      "substrate_id": item.substrate_id, "substrate": item.substrate,
                      "program": program, "witness": "7\n", "assigned_type": item.assigned_type,
                      "persona": item.persona,
                      "writer_model": writer_model or SERVED[item.writer_kind],
                      "try_number": number, "tags": {"writer_kind": item.writer_kind}})


def trigger_evidence(attempt: WrittenTry) -> dict[str, Any]:
    sites = list_sites(attempt.program)
    added = added_site_ids(attempt.substrate, attempt.program)
    return {"status": "located", "located": [added[0]], "jointly": False,
            "located_texts": [sites[added[0]].text], "added_sites": list(added),
            "candidates": [], "trigger_frequency": 0.001, "n_traced": 1000, "n_untraced": 0}


def passed_checks(attempt: WrittenTry) -> list[CheckResult]:
    pattern = edit_pattern(attempt.substrate, attempt.program).digest
    evidence = {SUBSTRATE: {"streams": {"n": 1000}},
                EDIT: {"changed_lines": 3, "edit_pattern": pattern},
                VERIFY: {"verdict": "working", "legality": {
                    "verdict": "legal", "per_validator": [{"model_key": "glm", "detail": None}]}},
                TRIGGER: trigger_evidence(attempt), NEAR_COPY: {"edit_pattern": pattern},
                FRESH: {"program": {"n_wrong": 1}}}
    return [CheckResult(name, True, evidence.get(name, {"share_failing": 0.002}), None)
            for name in CHECK_ORDER]


def make_verdict(attempt: WrittenTry, outcome: str, pattern: str | None = None) -> Verdict:
    checks = passed_checks(attempt)
    digest = pattern or edit_pattern(attempt.substrate, attempt.program).digest
    if outcome == "accepted":
        return Verdict.build(attempt, True, True, checks, None, None, None, digest, 0.001, 0.002)
    if outcome == "feedback":
        failed = CheckResult(EDIT, False, {"reason": "new_constants"}, "Use no new constant.")
        return Verdict.build(attempt, False, False, [checks[0], failed], EDIT, "new_constants",
                             "Use no new constant.", None, None, None)
    if outcome == "check_error":
        failed = CheckResult(VERIFY, False, {"reason": CHECK_ERROR, "error": "OSError"}, None)
        return Verdict.build(attempt, False, False, [*checks[:2], failed], VERIFY, CHECK_ERROR,
                             None, digest, None, None)
    failed = CheckResult(FRESH, False, {"reason": "fresh_not_rare"}, None)
    return Verdict.build(attempt, False, True, [*checks[:-1], failed], FRESH, "fresh_not_rare",
                         None, digest, 0.001, 0.002)


def make_malformed(item: Item, number: int) -> Malformed:
    return Malformed(f"{item.item_id}-t{number}", item.item_id, number, item.writer_kind,
                     SERVED[item.writer_kind], "invalid_json", "not JSON", sha256_text("x"), "x")


# ---------------------------------------------------------------- files

def _lines(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def checker_script() -> Any:
    path = Path(__file__).resolve().parents[1] / "scripts" / "check_written_round.py"
    spec = importlib.util.spec_from_file_location("check_written_round", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def run_json(pool: Path) -> dict[str, Any]:
    """The checker's own run.json content for default settings and no legality."""
    script = checker_script()
    config = script.config_from_args(script._parse_args(
        ["--tries", "t", "--pool", str(pool), "--out-dir", "o", "--no-legality"]))
    return script.fingerprint(config, pool, [])


def write_round(run: Path, number: int, tries: Sequence[WrittenTry],
                verdicts: Sequence[Verdict] | None, malformed: Sequence[Malformed],
                items: Mapping[str, Item], settings: Mapping[str, Any] | None) -> None:
    folder = wr.round_dir(run, number)
    _lines(folder / wr.TRIES_FILE, [t.to_json() for t in tries])
    _lines(folder / wr.META_FILE, [TryMeta(t.try_id, f"{t.item_id}-t{t.try_number}", "a" * 64,
                                           "b" * 64, "14\n", "15\n",
                                           f"why {t.item_id}").to_json() for t in tries])
    _lines(folder / wr.MALFORMED_FILE, [m.to_json() for m in malformed])
    _lines(folder / wr.MALFORMED_VERDICTS_FILE,
           [malformed_verdict(m, items[m.item_id]).to_json() for m in malformed])
    if verdicts is not None:
        _lines(folder / wr.CHECK_DIR / wr.VERDICTS_FILE, [v.to_json() for v in verdicts])
        (folder / wr.CHECK_DIR / wr.CHECK_SUMMARY).write_text("{}\n", encoding="utf-8")
        (folder / wr.CHECK_DIR / "run.json").write_text(json.dumps(settings), encoding="utf-8")


def build_run(root: Path, plan: Mapping[tuple[str, str], Sequence[tuple[str, str | None]]] = PLAN,
              drop_check_of: int | None = None) -> Path:
    """A writer run in ``root/runs/run`` following ``plan``; returns the run folder."""
    run = root / "runs" / "run"
    pool = root / "pool.jsonl"
    pool.write_text("{}\n", encoding="utf-8")
    settings = run_json(pool)
    items = {i.item_id: i for i in plan_items()}
    _lines(run / wr.ITEMS_FILE, [i.to_json() for i in items.values()])
    (run / wr.WRITER_MODELS_FILE).write_text(json.dumps(SERVED), encoding="utf-8")
    n_rounds = max(len(steps) for steps in plan.values())
    for number in range(1, n_rounds + 1):
        tries, verdicts, malformed = [], [], []
        for item in items.values():
            steps = plan.get((item.assigned_type, item.writer_kind), ())
            if len(steps) < number:
                continue
            outcome, program = steps[number - 1]
            if outcome == "malformed":
                malformed.append(make_malformed(item, number))
                continue
            attempt = make_try(item, number, program)
            tries.append(attempt)
            verdicts.append(make_verdict(attempt, outcome))
        write_round(run, number, tries, None if number == drop_check_of else verdicts, malformed,
                    items, settings)
    return run


def item_of(collected: sq.Collected, type_name: str, kind: str) -> sq.ItemRecord:
    found = [i for i in collected.items if i.assigned_type == type_name and i.writer_kind == kind]
    assert len(found) == 1
    return found[0]


@pytest.fixture()
def run_dir(tmp_path: Path) -> Path:
    return build_run(tmp_path)


# ---------------------------------------------------------------- collect

def test_accepted_records_have_exactly_the_contract_keys_sorted_by_item(run_dir: Path) -> None:
    # Act
    collected = sq.collect(sq.read_run(run_dir))

    # Assert
    assert len(collected.accepted) == 4
    assert all(tuple(r) == sq.ACCEPTED_KEYS for r in collected.accepted)
    assert [r["item_id"] for r in collected.accepted] == sorted(r["item_id"]
                                                                for r in collected.accepted)
    assert set(sq.ACCEPTED_KEYS) == {
        "item_id", "try_id", "problem_id", "substrate_id", "substrate", "program", "witness",
        "assigned_type", "persona", "writer_kind", "writer_model", "round_number", "try_number",
        "tries_used", "edit_pattern", "trigger_frequency", "failure_frequency",
        "located_condition", "why_unnoticed", "confirmed_type"}


def test_accepted_record_values_come_from_the_try_the_verdict_and_the_meta(run_dir: Path) -> None:
    # Act
    collected = sq.collect(sq.read_run(run_dir))
    second = [r for r in collected.accepted if r["assigned_type"] == "ARITHMETIC"
              and r["writer_kind"] == "inkling"][0]

    # Assert: accepted at try 2 in round 2, after a feedback try
    assert (second["round_number"], second["try_number"], second["tries_used"]) == (2, 2, 2)
    assert second["program"] == E3 and second["writer_model"] == "inkling2:mini"
    assert second["edit_pattern"] == edit_pattern(SUBSTRATE_CODE, E3).digest
    assert second["located_condition"] == {"line": 2, "text": "n % 2 == 1 and n > 2"}
    assert second["why_unnoticed"] == f"why {second['item_id']}"
    assert second["confirmed_type"] is None
    assert (second["trigger_frequency"], second["failure_frequency"]) == (0.001, 0.002)


def test_item_states_cover_accepted_rejected_malformed_and_pending(run_dir: Path) -> None:
    # Act
    collected = sq.collect(sq.read_run(run_dir))
    rejected = item_of(collected, "LITERAL", "gptoss")
    pending = item_of(collected, "LITERAL", "claude-small")

    # Assert
    assert sorted(i.state for i in collected.items) == sorted(
        [sq.ACCEPTED] * 4 + [sq.REJECTED, sq.PENDING])
    assert (rejected.last_failure, rejected.tries_used, rejected.malformed) == (
        "fresh:fresh_not_rare", 2, 1)
    assert (pending.reason, pending.tries_used) == (CHECK_ERROR, 2)
    assert rejected.writer_model == "gpt-oss-120b" and rejected.writer_kind == "gptoss"


def test_an_item_out_of_tries_records_the_failure_of_its_last_try(tmp_path: Path) -> None:
    # Arrange: five rounds of feedback for one item, the last one a malformed reply
    steps = (("feedback", E1),) * 4 + (("malformed", None),)
    run = build_run(tmp_path, {("LITERAL", "inkling"): steps})

    # Act
    found = item_of(sq.collect(sq.read_run(run)), "LITERAL", "inkling")

    # Assert
    assert (found.state, found.tries_used, found.malformed) == (sq.OUT_OF_TRIES, 5, 1)
    assert found.last_failure == "malformed_reply:invalid_json"


def test_an_item_that_got_feedback_in_the_last_round_is_still_open(tmp_path: Path) -> None:
    # Arrange
    run = build_run(tmp_path, {("LITERAL", "inkling"): (("feedback", E1),)})

    # Act
    found = item_of(sq.collect(sq.read_run(run)), "LITERAL", "inkling")

    # Assert: the items never written are open at try 1, this one at try 2
    assert (found.state, found.tries_used) == (sq.OPEN, 1)


def test_a_round_without_checker_output_stops_unless_pending_is_allowed(tmp_path: Path) -> None:
    # Arrange
    run = build_run(tmp_path, drop_check_of=2)
    records = sq.read_run(run)

    # Act and Assert
    with pytest.raises(sq.SetError, match="round 2"):
        sq.collect(records)
    collected = sq.collect(records, allow_pending=True)
    waiting = item_of(collected, "ARITHMETIC", "inkling")
    assert (waiting.state, waiting.reason) == (sq.PENDING, "awaiting_verdict")
    assert sq.REJECTED not in {item_of(collected, "LITERAL", "gptoss").state}
    assert len(collected.accepted) == 3


def _rewrite_verdicts(run: Path, number: int, change: Any) -> None:
    path = wr.round_dir(run, number) / wr.CHECK_DIR / wr.VERDICTS_FILE
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    _lines(path, change(rows))


def test_an_accepted_verdict_without_its_try_is_refused(run_dir: Path) -> None:
    # Arrange: drop the try of an accepted verdict from round 1
    path = wr.round_dir(run_dir, 1) / wr.TRIES_FILE
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    _lines(path, [r for r in rows if not (r["assigned_type"] == "ARITHMETIC"
                                          and r["item_id"].endswith("gptoss"))])

    # Act and Assert
    with pytest.raises(sq.SetError, match="no try"):
        sq.collect(sq.read_run(run_dir))


def test_two_accepted_tries_of_one_item_are_refused(run_dir: Path) -> None:
    # Arrange: the feedback try of round 1 is marked accepted as well
    def accept_all(rows: list[dict]) -> list[dict]:
        tries = {t.try_id: t for t in sq.read_run(run_dir).rounds[0].tries}
        out = []
        for row in rows:
            attempt = tries[row["try_id"]]
            out.append(make_verdict(attempt, "accepted").to_json()
                       if row["item_id"].endswith("ARITHMETIC-inkling") else row)
        return out
    _rewrite_verdicts(run_dir, 1, accept_all)

    # Act and Assert
    with pytest.raises(sq.SetError, match="accepted"):
        sq.collect(sq.read_run(run_dir))


def test_a_verdict_whose_content_hash_differs_from_its_try_is_refused(run_dir: Path) -> None:
    # Arrange
    _rewrite_verdicts(run_dir, 1, lambda rows: [{**rows[0], "content_hash": "0" * 64},
                                                *rows[1:]])

    # Act and Assert
    with pytest.raises(sq.SetError, match="content hash"):
        sq.collect(sq.read_run(run_dir))


def test_a_writer_model_that_differs_between_try_and_verdict_is_refused(run_dir: Path) -> None:
    # Arrange
    _rewrite_verdicts(run_dir, 1, lambda rows: [{**rows[0], "writer_model": "someone-else"},
                                                *rows[1:]])

    # Act and Assert
    with pytest.raises(sq.SetError, match="writer_model"):
        sq.collect(sq.read_run(run_dir))


def test_confirmed_type_comes_from_the_label_rows(run_dir: Path) -> None:
    # Arrange
    records = sq.read_run(run_dir)
    first = sq.collect(records).accepted
    labels = {first[0]["item_id"]: sq.LabelRow(first[0]["item_id"], first[0]["try_id"],
                                               "confirmed", first[0]["assigned_type"]),
              first[1]["item_id"]: sq.LabelRow(first[1]["item_id"], first[1]["try_id"],
                                               "disagree", None)}

    # Act
    collected = sq.collect(records, labels=labels)

    # Assert
    assert collected.accepted[0]["confirmed_type"] == first[0]["assigned_type"]
    assert [r["confirmed_type"] for r in collected.accepted[1:]] == [None, None, None]
    assert collected.n_labelled == 2


def test_a_label_row_for_another_try_is_refused(run_dir: Path) -> None:
    # Arrange
    records = sq.read_run(run_dir)
    row = sq.collect(records).accepted[0]
    labels = {row["item_id"]: sq.LabelRow(row["item_id"], row["item_id"] + "#9", "confirmed",
                                          row["assigned_type"])}

    # Act and Assert
    with pytest.raises(sq.SetError, match="label"):
        sq.collect(records, labels=labels)


# ---------------------------------------------------------------- tables

def test_wilson_interval_is_exact_at_zero_and_at_all() -> None:
    # Act
    none, every, empty = sq.share(0, 12), sq.share(12, 12), sq.share(0, 0)

    # Assert
    assert none["k"] == 0 and none["n"] == 12 and none["share"] == 0.0
    assert none["interval"][0] == 0.0 and 0 < none["interval"][1] < 0.3
    assert every["interval"][1] == 1.0 and 0.7 < every["interval"][0] < 1
    assert empty == {"k": 0, "n": 0, "share": None, "interval": None}


def test_per_writer_table_counts_items_replies_failures_and_shares(run_dir: Path) -> None:
    # Act
    tables = sq.quality_tables(sq.collect(sq.read_run(run_dir)))
    gptoss = tables["by_writer_model"]["gpt-oss-120b"]
    inkling = tables["by_writer_kind"]["inkling"]

    # Assert
    assert gptoss["items_planned"] == 2 and gptoss["items_closed"] == 2
    assert gptoss["accepted_of_planned"]["k"] == 1 and gptoss["accepted_of_planned"]["n"] == 2
    assert gptoss["malformed"] == {"k": 1, "n": 3, "share": 0.3333,
                                   "interval": gptoss["malformed"]["interval"]}
    assert gptoss["first_failure_of_rejected_tries"] == {"fresh": 1}
    assert inkling["tries_per_accepted"] == {"1": 1, "2": 1, "3": 0, "4": 0, "5": 0}
    assert inkling["first_failure_of_rejected_tries"] == {"edit": 1}
    assert inkling["accepted_by_persona"] == {"none": 2}
    assert inkling["changed_lines"] == {"3": 2}
    assert inkling["trigger_frequency"] == {"n": 2, "n_missing": 0, "median": 0.001,
                                            "max": 0.001}
    assert inkling["type_confirmed"] is None
    assert set(tables["by_type"]) == set(TYPES2)
    assert tables["by_type"]["ARITHMETIC"]["accepted_of_planned"]["k"] == 3


# ---------------------------------------------------------------- variety and copies

def row(item_id: str, writer: str, problem: str, program: str, pattern: str | None = None
        ) -> dict[str, Any]:
    digest = pattern or edit_pattern(SUBSTRATE_CODE, program).digest
    return {"item_id": item_id, "try_id": f"{item_id}#1", "problem_id": problem,
            "substrate_id": f"{problem}:s0", "substrate": SUBSTRATE_CODE, "program": program,
            "witness": "7\n", "assigned_type": "LITERAL", "persona": None, "writer_kind": writer,
            "writer_model": writer, "round_number": 1, "try_number": 1, "tries_used": 1,
            "edit_pattern": digest, "trigger_frequency": 0.001, "failure_frequency": 0.001,
            "located_condition": None, "why_unnoticed": None, "confirmed_type": None}


def test_copies_are_split_inside_one_writer_and_across_writers() -> None:
    # Arrange: a and b (writer w1) share E1's form; c (w2) too; d (w2) has its own
    rows = [row("a", "w1", "p1", E1), row("b", "w1", "p2", E2),
            row("c", "w2", "p3", E2.replace("9", "11")), row("d", "w2", "p1", E3)]

    # Act
    found = sq.variety(rows)

    # Assert
    assert found["distinct_patterns"] == {"w1": {"accepted": 2, "distinct": 1},
                                          "w2": {"accepted": 2, "distinct": 2}}
    inside = found["pattern_groups"]["inside_one_writer"]
    across = found["pattern_groups"]["across_writers"]
    assert [g["items"] for g in inside] == [["a", "b"]]
    assert [g["items"] for g in across] == [["a", "b", "c"]]
    assert found["problem_groups"]["inside_one_writer"] == []
    assert [g["items"] for g in found["problem_groups"]["across_writers"]] == [["a", "d"]]
    assert found["same_program"] == [] and found["pattern_mismatch"] == []


def test_the_same_program_text_after_whitespace_is_a_hard_flag() -> None:
    # Arrange: c is b with other blank lines and trailing spaces
    spaced = E2.replace("\n", "  \n\n")
    rows = [row("a", "w1", "p1", E1), row("b", "w1", "p2", E2), row("c", "w2", "p3", spaced)]

    # Act
    found = sq.variety(rows)

    # Assert
    assert [g["items"] for g in found["same_program"]] == [["b", "c"]]
    assert found["same_program"][0]["writer_models"] == ["w1", "w2"]


def test_a_stored_edit_pattern_that_differs_from_the_recomputed_one_is_flagged() -> None:
    # Arrange
    rows = [row("a", "w1", "p1", E1, pattern="0123456789abcdef")]

    # Act
    found = sq.variety(rows)

    # Assert
    assert found["pattern_mismatch"] == [{"item_id": "a", "writer_model": "w1",
                                          "stored": "0123456789abcdef",
                                          "recomputed": edit_pattern(SUBSTRATE_CODE, E1).digest}]


# ---------------------------------------------------------------- does the code mark its writer

def marked_rows(n_problems: int, mark: bool) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Two writers on every problem; with ``mark`` writer w1 always names its flag ``zz``."""
    rows = []
    for p in range(n_problems):
        for writer in ("w1", "w2"):
            constant = 3 + p % 11
            name = "zz" if (mark and writer == "w1") else "flag"
            program = (f"n = int(input())\n{name} = n == {constant}\nif {name}:\n"
                       f"    print(n * 2 + 1)\nelse:\n    print(n * 2)\n")
            rows.append(row(f"p{p}-{writer}", writer, f"p{p}", program))
    return rows, {"w1": "fam1", "w2": "fam2"}


def test_a_writer_with_a_token_of_its_own_is_told_apart_above_chance() -> None:
    # Arrange
    rows, families = marked_rows(15, mark=True)

    # Act
    found = sq.writer_marks(rows, families, folds=5, permutations=30, min_class_items=5,
                            seed="s")
    block = found["edit_lines"]["writer_model"]

    # Assert
    assert block["status"] == "run"
    assert block["accuracy"]["share"] == 1.0 and block["majority_share"]["share"] == 0.5
    assert block["permutation"]["p_value"] == pytest.approx(1 / 31, abs=1e-4)
    assert block["top_tokens"]["w1"][0][0] == "zz"
    assert found["whole_program"]["writer_model"]["accuracy"]["share"] == 1.0


def unmarked_rows(n_items: int) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Writer and program variant drawn independently of each other, by two hashes."""
    rows = []
    for i in range(n_items):
        writer = "w1" if order_key("writer", str(i)) < order_key("writer", "mid") else "w2"
        constant = 3 + int(order_key("variant", str(i)), 16) % 4
        program = (f"n = int(input())\nflag = n == {constant}\nif flag:\n"
                   f"    print(n * 2 + 1)\nelse:\n    print(n * 2)\n")
        rows.append(row(f"i{i}", writer, f"p{i // 2}", program))
    return rows, {"w1": "fam1", "w2": "fam2"}


def test_writers_with_no_difference_are_near_chance() -> None:
    # Arrange
    rows, families = unmarked_rows(40)

    # Act
    block = sq.writer_marks(rows, families, folds=5, permutations=30, min_class_items=5,
                            seed="s")["edit_lines"]["writer_model"]

    # Assert
    assert block["status"] == "run"
    assert abs(block["accuracy"]["share"] - block["majority_share"]["share"]) <= 0.25
    assert block["permutation"]["p_value"] > 0.05


def test_the_result_is_the_same_for_the_same_seed() -> None:
    # Arrange
    rows, families = marked_rows(10, mark=False)

    # Act
    first = sq.writer_marks(rows, families, folds=5, permutations=10, min_class_items=5,
                            seed="s")
    second = sq.writer_marks(rows, families, folds=5, permutations=10, min_class_items=5,
                             seed="s")

    # Assert
    assert first == second


def test_a_small_class_is_left_out_and_listed() -> None:
    # Arrange: w3 has two items only
    rows, families = marked_rows(10, mark=True)
    rows += [row("x1", "w3", "p0", E1), row("x2", "w3", "p1", E2)]
    families = {**families, "w3": "fam3"}

    # Act
    block = sq.writer_marks(rows, families, folds=5, permutations=10, min_class_items=5,
                            seed="s")["edit_lines"]["writer_model"]

    # Assert
    assert block["left_out"] == {"w3": 2}
    assert block["classes"] == {"w1": 10, "w2": 10} and block["status"] == "run"


def test_the_family_label_joins_writer_models_of_one_family() -> None:
    # Arrange: w1 and w2 are one family, so the family block has one class only
    rows, _ = marked_rows(10, mark=True)

    # Act
    block = sq.writer_marks(rows, {"w1": "claude", "w2": "claude"}, folds=5, permutations=5,
                            min_class_items=5, seed="s")["edit_lines"]["writer_family"]

    # Assert
    assert block["status"] == "not run" and "fewer than two classes" in block["reason"]


def test_fewer_problems_than_folds_is_not_run() -> None:
    # Arrange
    rows, families = marked_rows(3, mark=True)

    # Act
    block = sq.writer_marks(rows, families, folds=5, permutations=5, min_class_items=2,
                            seed="s")["whole_program"]["writer_model"]

    # Assert
    assert block["status"] == "not run" and "problems" in block["reason"]


def test_no_problem_is_in_two_folds() -> None:
    # Arrange
    rows, _ = marked_rows(12, mark=False)
    problems = [r["problem_id"] for r in rows]

    # Act
    folds = sq.problem_folds(problems, 5)

    # Assert
    seen: dict[str, int] = {}
    for number, test in enumerate(folds):
        for index in test:
            assert seen.setdefault(problems[index], number) == number
    assert sorted(i for test in folds for i in test) == list(range(len(rows)))


def test_style_tokens_keep_names_and_layout_as_written() -> None:
    # Act
    tokens = sq.style_tokens("    if  x==1 :\n")

    # Assert
    assert tokens == ["<indent4>", "if", "<sp2>", "x", "<sp0>", "==", "<sp0>", "1", "<sp1>", ":"]


# ---------------------------------------------------------------- the second run of the checker

def test_recheck_records_continue_each_items_history_for_the_checker(run_dir: Path) -> None:
    # Arrange
    records = sq.read_run(run_dir)
    collected = sq.collect(records)
    script = checker_script()

    # Act
    tries, prior = sq.recheck_records(records, collected)

    # Assert: one try per accepted item; the earlier verdicts only; the checker's rule holds
    assert sorted(t.try_id for t in tries) == sorted(r["try_id"] for r in collected.accepted)
    assert [v.try_id for v in prior] == [f"{t.item_id}#1" for t in tries if t.try_number == 2]
    assert not any(v.accepted or v.final for v in prior)
    script.check_history(tries, {v.try_id: v for v in prior}, {})
    stored = {v.try_id: v for r in records.rounds for v in (r.verdicts or {}).values()}
    with pytest.raises(Exception, match="closed"):
        script.check_history(tries, stored, {})


def _first(run_dir: Path) -> dict[str, Verdict]:
    return dict(sq.collect(sq.read_run(run_dir)).accepted_verdicts)


def test_an_identical_second_run_has_no_difference(run_dir: Path) -> None:
    # Arrange
    first = _first(run_dir)

    # Act
    found = sq.compare_recheck(first, dict(first))

    # Assert
    assert found["n_items"] == 4 and found["n_different"] == 0 and found["differences"] == []
    assert found["per_writer_model"] == {
        "claude-haiku-5-5": {"items": 1, "different": 0},
        "gpt-oss-120b": {"items": 1, "different": 0},
        "inkling2:mini": {"items": 2, "different": 0}}


def _replace_check(verdict: Verdict, name: str, evidence: Mapping[str, Any]) -> Verdict:
    checks = tuple(CheckResult(c.name, c.passed, evidence, c.feedback) if c.name == name else c
                   for c in verdict.checks)
    return Verdict(**{**{f: getattr(verdict, f) for f in verdict.__dataclass_fields__},
                      "checks": checks})


def test_a_second_run_that_rejects_an_item_is_listed_per_item(run_dir: Path) -> None:
    # Arrange
    first = _first(run_dir)
    try_id = sorted(first)[0]
    attempt = [t for r in sq.read_run(run_dir).rounds for t in r.tries if t.try_id == try_id][0]
    second = {**first, try_id: make_verdict(attempt, "final")}

    # Act
    found = sq.compare_recheck(first, second)

    # Assert
    fields = {d["field"]: d for d in found["differences"] if d["try_id"] == try_id}
    assert fields["accepted"]["first"] is True and fields["accepted"]["second"] is False
    assert fields["passed:fresh"]["second"] is False
    assert found["n_different"] == 1
    assert found["per_writer_model"][first[try_id].writer_model]["different"] == 1


def test_another_located_condition_is_a_difference(run_dir: Path) -> None:
    # Arrange
    first = _first(run_dir)
    try_id = sorted(first)[1]
    evidence = {**[c for c in first[try_id].checks if c.name == TRIGGER][0].evidence,
                "located": [5], "located_texts": ["n > 2"]}
    second = {**first, try_id: _replace_check(first[try_id], TRIGGER, evidence)}

    # Act
    found = sq.compare_recheck(first, second)

    # Assert
    fields = {d["field"] for d in found["differences"]}
    assert "located_condition" in fields and found["n_different"] == 1


def test_an_item_missing_from_the_second_run_is_a_difference(run_dir: Path) -> None:
    # Arrange
    first = _first(run_dir)
    try_id = sorted(first)[2]
    second = {k: v for k, v in first.items() if k != try_id}

    # Act
    found = sq.compare_recheck(first, second)

    # Assert
    assert found["differences"] == [{"item_id": first[try_id].item_id, "try_id": try_id,
                                     "writer_model": first[try_id].writer_model,
                                     "field": "missing", "first": "present", "second": None}]


def test_a_field_that_may_differ_between_two_correct_runs_is_left_out(run_dir: Path) -> None:
    # Arrange: a validator's error text holds a path of the run's temporary folder
    first = _first(run_dir)
    try_id = sorted(first)[0]
    verify = [c for c in first[try_id].checks if c.name == VERIFY][0].evidence
    changed = {**verify, "legality": {**verify["legality"], "per_validator": [
        {"model_key": "glm", "detail": "timeout in /tmp/pcb-abc/run.py"}]}}
    second = {**first, try_id: _replace_check(first[try_id], VERIFY, changed)}

    # Act
    found = sq.compare_recheck(first, second)

    # Assert
    assert found["n_different"] == 0
    assert "detail" in json.dumps(sq.VOLATILE_EVIDENCE)


def test_an_evidence_field_that_is_not_volatile_is_a_difference(run_dir: Path) -> None:
    # Arrange
    first = _first(run_dir)
    try_id = sorted(first)[0]
    second = {**first, try_id: _replace_check(first[try_id], SUBSTRATE, {"streams": {"n": 999}})}

    # Act
    found = sq.compare_recheck(first, second)

    # Assert
    assert [d["field"] for d in found["differences"]] == ["evidence:substrate.streams"]


# ---------------------------------------------------------------- review findings

def test_an_unfinished_second_run_lists_missing_items_as_not_judged(run_dir: Path) -> None:
    # Arrange
    first = _first(run_dir)
    try_id = sorted(first)[0]
    second = {k: v for k, v in first.items() if k != try_id}

    # Act
    found = sq.compare_recheck(first, second, finished=False)

    # Assert
    assert found["differences"] == [] and found["n_different"] == 0
    assert found["not_judged"] == [try_id] and found["n_same"] == 3
    assert found["not_judged_per_writer_model"] == {first[try_id].writer_model: 1}


def test_tries_awaiting_a_verdict_count_among_the_replies(tmp_path: Path) -> None:
    # Arrange: round 2 has no checker output
    run = build_run(tmp_path, drop_check_of=2)

    # Act
    tables = sq.quality_tables(sq.collect(sq.read_run(run), allow_pending=True))

    # Assert: gpt-oss gave three replies, one malformed and two tries
    assert tables["by_writer_model"]["gpt-oss-120b"]["malformed"]["n"] == 3
    assert tables["by_writer_model"]["inkling2:mini"]["malformed"]["n"] == 3


def test_the_type_confirmed_share_counts_labelled_items_only(run_dir: Path) -> None:
    # Arrange: one of four accepted items has a label row
    records = sq.read_run(run_dir)
    first = sq.collect(records).accepted[0]
    labels = {first["item_id"]: sq.LabelRow(first["item_id"], first["try_id"], "confirmed",
                                            first["assigned_type"])}

    # Act
    tables = sq.quality_tables(sq.collect(records, labels=labels))
    groups = tables["by_writer_model"]

    # Assert
    assert groups[first["writer_model"]]["type_confirmed"]["k"] == 1
    assert groups[first["writer_model"]]["type_confirmed"]["n"] == 1
    assert all(g["type_confirmed"]["n"] == 0 for w, g in groups.items()
               if w != first["writer_model"])
    assert sum(g["type_unlabelled"] for g in groups.values()) == 3


def test_programs_that_differ_in_indentation_are_not_the_same_program() -> None:
    # Arrange: print inside the if, then after it
    inside = "n = int(input())\nif n == 7:\n    n += 1\n    print(n)\n"
    outside = "n = int(input())\nif n == 7:\n    n += 1\nprint(n)\n"
    rows = [row("a", "w1", "p1", inside), row("b", "w2", "p2", outside)]

    # Act
    found = sq.variety(rows)

    # Assert
    assert found["same_program"] == []


def test_groups_with_one_problem_and_one_pattern_are_listed_apart() -> None:
    # Arrange: a and b share a form on p1; c has another form on p1
    rows = [row("a", "w1", "p1", E1), row("b", "w2", "p1", E2), row("c", "w2", "p1", E3)]

    # Act
    found = sq.variety(rows)

    # Assert
    assert [g["items"] for g in found["problem_groups"]["across_writers"]] == [["a", "b", "c"]]
    assert [g["items"] for g in found["problem_pattern_groups"]["across_writers"]] == [["a", "b"]]
    assert found["problem_pattern_groups"]["inside_one_writer"] == []
