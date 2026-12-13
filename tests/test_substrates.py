"""Selection of substrates from a generation run and its test labels (pcb.substrates)."""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import pytest

from pcb import substrates as sb
from pcb.data.pool import Problem, Reference
from pcb.gen_label import Generation, label_one
from pcb.trace import SiteStats, TraceChannelError, TraceTable, list_sites
from pcb.verify import Verifier

DOUBLE = "n = int(input())\nprint(n * 2)\n"
SAME_AFTER_LAYOUT = "n=int(input())\n\n\nprint( n*2 )   \n\n"
WITH_COMMENT = "n = int(input())\nprint(n * 2)  # double\n"
OTHERS = ("n = int(input())\nprint(2 * n)\n", "n = int(input())\nprint(n + n)\n",
          "n = int(input())\nprint(n << 1)\n", "x = int(input())\nprint(x * 2)\n",
          "print(int(input()) * 2)\n")
FAILING = "n = int(input())\nprint(n * 3)\n"
TESTS = (("1\n", "2\n", "10\n"), ("2\n", "4\n", "20\n"))


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _answer(program: str) -> str:
    return f"```python\n{program}```"


def _gen(problem_id: str, index: int, text: str, finish: str = "stop") -> dict:
    return {"gen_id": f"r2:{problem_id}:{index}", "run_tag": "r2", "problem_id": problem_id,
            "split": "probe_train", "sample_index": index, "text": text,
            "finish_reason": finish, "n_tokens": 10}


def _label(gen: dict, label: str) -> dict:
    code = sb.parse_turn1(gen["text"]).program
    return {"gen_id": gen["gen_id"], "problem_id": gen["problem_id"],
            "text_sha256": _sha(gen["text"]), "label": label,
            "raw_code_sha256": _sha(code) if code is not None else None}


def _run_of_problem_1() -> tuple[list[dict], dict[str, dict]]:
    """Sample order: a passing program, its layout copy, a commented copy, a failing
    program, a malformed answer, an answer cut by length, then five more passing ones."""
    rows = [(DOUBLE, "clean"), (SAME_AFTER_LAYOUT, "clean"), (WITH_COMMENT, "clean"),
            (FAILING, "clean_but_wrong")]
    gens = [_gen("1", i, _answer(p)) for i, (p, _) in enumerate(rows)]
    labels = [_label(g, lab) for g, (_, lab) in zip(gens, rows)]
    malformed = _gen("1", 4, DOUBLE)
    cut = _gen("1", 5, _answer(DOUBLE), finish="length")
    gens += [malformed, cut]
    labels += [_label(malformed, "malformed"), _label(cut, "malformed")]
    for i, program in enumerate(OTHERS, start=6):
        gens.append(_gen("1", i, _answer(program)))
        labels.append(_label(gens[-1], "clean"))
    failing_only = _gen("2", 0, _answer(FAILING))
    gens.append(failing_only)
    labels.append(_label(failing_only, "clean_but_wrong"))
    return gens, {r["gen_id"]: r for r in labels}


# ---------------------------------------------------------------- normalisation


def test_normalisation_removes_blank_lines_and_layout_only() -> None:
    # Act and Assert
    assert sb.normalise_program(SAME_AFTER_LAYOUT) == sb.normalise_program(DOUBLE)
    assert sb.normalise_program(WITH_COMMENT) == sb.normalise_program(DOUBLE)
    assert sb.normalise_program("if 1:\n  x = 1\n") == sb.normalise_program("if 1:\n    x = 1\n")
    assert sb.normalise_program('print("a  b")\n') != sb.normalise_program('print("a b")\n')
    assert sb.normalise_program("if a:\n    x\n    y\n") != \
        sb.normalise_program("if a:\n    x\ny\n")


def test_normalisation_keeps_f_strings_exactly_as_written() -> None:
    # Arrange: on Python 3.12 an escaped brace arrives as one brace in the f-string tokens
    escaped = 'x=1\nprint(f"{{x }}")\n'
    replaced = 'x=1\nprint(f"{x}")\n'
    # Act and Assert
    assert sb.normalise_program(escaped) != sb.normalise_program(replaced)
    assert sb.normalise_program(replaced) == 'x = 1\nprint ( f"{x}" )\n'
    assert sb.normalise_program('print( f"{x}" ,f"{y!r:>{w}}")\n') == \
        sb.normalise_program('print(f"{x}", f"{y!r:>{w}}")\n')
    nested = "print(f\"{f'{a}'}\" + f'''\n{b}\n''')\n"
    assert sb.normalise_program(nested) == "print ( f\"{f'{a}'}\" + f'''\n{b}\n''' )\n"


# ---------------------------------------------------------------- selection


def test_duplicates_after_normalisation_collapse_to_the_first() -> None:
    # Arrange
    gens, labels = _run_of_problem_1()
    # Act
    chosen = sb.select_substrates(sb.join_answers(gens, labels))
    # Assert
    assert chosen[0].gen_id == "r2:1:0" and chosen[0].source == DOUBLE
    assert chosen[0].copies == 2
    assert "r2:1:1" not in {s.gen_id for s in chosen}


def test_programs_with_comments_failing_or_malformed_are_not_chosen() -> None:
    # Arrange
    gens, labels = _run_of_problem_1()
    # Act
    answers = sb.join_answers(gens, labels)
    chosen = sb.select_substrates(answers)
    # Assert
    ids = {s.gen_id for s in chosen}
    assert not ids & {"r2:1:2", "r2:1:3", "r2:1:4", "r2:1:5", "r2:2:0"}
    reasons = {a.gen_id: sb.ineligible_reason(a) for a in answers}
    assert reasons["r2:1:2"] == sb.HAS_COMMENTS
    assert reasons["r2:1:3"] == sb.FAILS_TESTS
    assert reasons["r2:1:4"] == sb.MALFORMED
    assert reasons["r2:1:5"] == sb.CUT_BY_LENGTH
    assert reasons["r2:1:0"] is None


def test_at_most_four_per_problem_in_sample_order() -> None:
    # Arrange
    gens, labels = _run_of_problem_1()
    # Act
    chosen = sb.select_substrates(sb.join_answers(gens, labels))
    # Assert
    assert [s.gen_id for s in chosen] == ["r2:1:0", "r2:1:6", "r2:1:7", "r2:1:8"]
    assert [s.rank for s in chosen] == [0, 1, 2, 3]
    assert all(s.source_sha256 == _sha(s.source) for s in chosen)
    assert len({s.substrate_id for s in chosen}) == 4


def test_selection_does_not_depend_on_input_order() -> None:
    # Arrange
    gens, labels = _run_of_problem_1()
    shuffled = list(gens)
    random.Random(3).shuffle(shuffled)
    # Act
    first = sb.select_substrates(sb.join_answers(gens, labels))
    second = sb.select_substrates(sb.join_answers(shuffled, labels))
    # Assert
    assert first == second


def test_per_problem_cap_is_a_setting() -> None:
    # Arrange
    gens, labels = _run_of_problem_1()
    # Act
    chosen = sb.select_substrates(sb.join_answers(gens, labels), per_problem=2)
    # Assert
    assert [s.gen_id for s in chosen] == ["r2:1:0", "r2:1:6"]


def test_answers_the_labeller_refused_are_not_counted_as_failing_tests() -> None:
    # Arrange: round 1's labeller on four answers that are well formed under version 2
    problem = Problem("1", "interview", "Double n.", TESTS[0], TESTS[1],
                      (Reference(0, DOUBLE),), ())
    texts = ["```cpp\nprint(1)\n```", "```python\n```", _answer("import os\nprint(1)\n"),
             _answer(FAILING)]
    gens = [_gen("1", i, text) for i, text in enumerate(texts)]
    labels = {g["gen_id"]: label_one(problem, Generation(**g), Verifier()) for g in gens}
    answers = sb.join_answers(gens, labels)
    # Act
    summary = sb.solve_rate(answers, sb.select_substrates(answers))
    # Assert
    assert all(a.turn1.ok for a in answers)
    assert [sb.ineligible_reason(a) for a in answers] == [
        sb.MALFORMED_BY_LABELLER, sb.MALFORMED_BY_LABELLER, sb.REJECTED_BY_LABELLER,
        sb.FAILS_TESTS]
    assert summary["not_eligible_by_reason"] == {"malformed_by_labeller": 2,
                                                 "rejected_by_labeller": 1, "fails_tests": 1}
    refused = summary["refused_by_labeller"]
    assert sum(refused.values()) == 3
    assert all(key.split(":")[0] in {"malformed", "rejected"} for key in refused)
    assert {a.label_reason for a in answers[:3]} == {k.split(":", 1)[1] for k in refused}


def test_an_unknown_label_is_refused() -> None:
    # Arrange
    gens, labels = _run_of_problem_1()
    labels["r2:1:3"] = {**labels["r2:1:3"], "label": "strange"}
    # Act and Assert
    with pytest.raises(sb.SubstrateError, match="strange"):
        sb.join_answers(gens, labels)


def test_a_passing_program_with_a_docstring_is_not_chosen() -> None:
    # Arrange
    documented = '"""Read n and print 2n."""\nn = int(input())\nprint(n * 2)\n'
    gens = [_gen("1", 0, _answer(documented)), _gen("1", 1, _answer(DOUBLE))]
    labels = {g["gen_id"]: _label(g, "clean") for g in gens}
    answers = sb.join_answers(gens, labels)
    # Act
    chosen = sb.select_substrates(answers)
    summary = sb.solve_rate(answers, chosen)
    # Assert
    assert answers[0].turn1.has_comments is False
    assert sb.ineligible_reason(answers[0]) == sb.HAS_DOCSTRING
    assert [s.gen_id for s in chosen] == ["r2:1:1"]
    assert summary["passing_with_docstrings"] == 1


def test_label_for_another_text_is_refused() -> None:
    # Arrange
    gens, labels = _run_of_problem_1()
    labels["r2:1:0"] = {**labels["r2:1:0"], "text_sha256": _sha("other")}
    # Act and Assert
    with pytest.raises(sb.SubstrateError, match="text"):
        sb.join_answers(gens, labels)


def test_missing_label_is_refused() -> None:
    # Arrange
    gens, labels = _run_of_problem_1()
    del labels["r2:1:6"]
    # Act and Assert
    with pytest.raises(sb.SubstrateError, match="no label"):
        sb.join_answers(gens, labels)


def test_round_1_labeller_runs_the_tests_of_a_version_2_answer() -> None:
    # Arrange
    problem = Problem("1", "interview", "Double n.", TESTS[0], TESTS[1],
                      (Reference(0, DOUBLE),), ())
    gen = _gen("1", 0, _answer(DOUBLE))
    # Act
    record = label_one(problem, Generation(**gen), Verifier())
    # Assert
    assert record["label"] == "clean"
    assert record["raw_code_sha256"] == _sha(sb.parse_turn1(gen["text"]).program)


# ---------------------------------------------------------------- solve-rate summary


def test_solve_rate_summary_counts() -> None:
    # Arrange
    gens, labels = _run_of_problem_1()
    answers = sb.join_answers(gens, labels)
    # Act
    summary = sb.solve_rate(answers, sb.select_substrates(answers))
    # Assert
    assert summary["answers"] == 12 and summary["problems"] == 2
    assert summary["problems_with_a_passing_answer"] == 1
    assert summary["passing"]["n"] == 8
    assert summary["malformed"]["n"] == 2
    assert summary["malformed"]["by_reason"] == {"length_limit": 1, "no_code_block": 1}
    assert summary["with_comments"]["n"] == 1
    assert summary["distinct_passing_programs_per_problem"] == {"0": 1, "6": 1}
    assert summary["distinct_eligible_programs_per_problem"] == {"0": 1, "6": 1}
    assert summary["substrates"] == 4
    assert summary["substrates_per_problem"] == {"0": 1, "4": 1}


# ---------------------------------------------------------------- rare conditions


SPECIAL = ("n = int(input())\nif n > 100:\n    if n == 5:\n        n = 6\n"
           "if n == 7:\n    print(14)\nelse:\n    print(n * 2)\n")
NO_CONDITION = "print(int(input()) * 2)\n"
INPUTS = ("1\n", "2\n", "3\n", "4\n", "7\n")


def _table(source: str, stats: list[tuple[int, int, int]], n_traced: int,
           untraced: tuple[int, ...] = ()) -> TraceTable:
    sites = tuple(list_sites(source))
    return TraceTable(sites, (), tuple(SiteStats(i, *s) for i, s in enumerate(stats)),
                      n_traced + len(untraced), n_traced, untraced)


def test_condition_classes_from_a_table() -> None:
    # Arrange: n > 100 never true; n == 5 never evaluated; n == 7 true on 1 of 200
    table = _table(SPECIAL, [(200, 0, 200), (0, 0, 0), (200, 1, 199)], 200)
    # Act
    found = sb.rare_conditions(table)
    # Assert
    assert found.status == sb.TRACED
    assert found.never == (0,) and found.rare == (2,)
    assert found.never_evaluated == (1,) and found.constant == ()


def test_constant_conditions_are_kept_apart() -> None:
    # Arrange
    source = "while True:\n    print(1)\n    break\n"
    table = _table(source, [(3, 3, 0)], 3)
    # Act
    found = sb.rare_conditions(table)
    # Assert
    assert found.never == () and found.constant == (0,)


def test_table_with_too_many_untraced_inputs_is_not_counted() -> None:
    # Arrange
    table = _table(SPECIAL, [(10, 0, 10), (0, 0, 0), (10, 1, 9)], 10, untraced=(10, 11))
    # Act
    found = sb.rare_conditions(table)
    # Assert
    assert found.status == sb.UNTRACED and found.rare == () and found.never == ()


def test_rare_condition_count_on_two_toy_substrates() -> None:
    # Arrange
    toys = {"special": SPECIAL, "plain": NO_CONDITION}
    # Act
    default = {k: sb.trace_conditions(src, INPUTS) for k, src in toys.items()}
    loose = {k: sb.trace_conditions(src, INPUTS, rare_share=0.2) for k, src in toys.items()}
    summary = sb.rare_condition_summary(list(default.values()))
    # Assert
    assert default["special"].never == (0,) and default["special"].rare == ()
    assert loose["special"].rare == (2,) and loose["special"].never_evaluated == (1,)
    assert default["plain"].n_sites == 0 and not default["plain"].never
    assert summary["traced"] == 2
    assert summary["with_rare_condition"] == 0
    assert summary["with_never_condition"] == 1
    assert summary["with_rare_or_never_condition"] == 1


def test_a_tracing_error_is_recorded_for_its_substrate_only(
        monkeypatch: pytest.MonkeyPatch) -> None:
    # Arrange
    gens = [_gen("1", 0, _answer(SPECIAL)), _gen("1", 1, _answer(NO_CONDITION))]
    labels = {g["gen_id"]: _label(g, "clean") for g in gens}
    chosen = sb.select_substrates(sb.join_answers(gens, labels))
    real = sb.trace_table

    def flaky(source, inputs, **kwargs):
        if source == SPECIAL:
            raise TraceChannelError("a run with status ok and exit code 0 left no trace")
        return real(source, inputs, **kwargs)

    monkeypatch.setattr(sb, "trace_table", flaky)
    # Act
    found = sb.trace_substrates(chosen, {"1": INPUTS}, sb.DEFAULT_RARE_SHARE, workers=0)
    summary = sb.rare_condition_summary(found)
    # Assert
    assert [c.status for c in found] == [sb.TRACE_ERROR, sb.TRACED]
    assert "left no trace" in found[0].error and found[0].to_json()["error"] == found[0].error
    assert summary["trace_error"] == 1 and summary["traced"] == 1 and summary["untraced"] == 0


def test_a_bad_generated_inputs_line_is_a_selection_error(tmp_path: Path) -> None:
    # Arrange
    path = tmp_path / "inputs.jsonl"
    path.write_text('{"problem_id": "1", "inputs": ["1\\n"]}\n{not json\n', encoding="utf-8")
    # Act and Assert
    with pytest.raises(sb.SubstrateError, match=":2:"):
        sb.read_generated_inputs(path)


# ---------------------------------------------------------------- the command


def _write_lines(path: Path, rows: list[dict]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def test_command_writes_substrates_conditions_and_summary(tmp_path: Path) -> None:
    # Arrange
    problem = Problem("1", "interview", "Double n.", TESTS[0], TESTS[1],
                      (Reference(0, DOUBLE),), ())
    pool = _write_lines(tmp_path / "pool.jsonl", [problem.to_json()])
    gens = [_gen("1", 0, _answer(SPECIAL)), _gen("1", 1, _answer(NO_CONDITION)),
            _gen("1", 2, _answer(FAILING))]
    labels = [_label(gens[0], "clean"), _label(gens[1], "clean"),
              _label(gens[2], "clean_but_wrong")]
    gen_file = _write_lines(tmp_path / "generations.jsonl", gens)
    label_file = _write_lines(tmp_path / "labels.jsonl", labels)
    extra = _write_lines(tmp_path / "inputs.jsonl", [{"problem_id": "1", "inputs": ["7\n"]}])
    out = tmp_path / "out"
    # Act
    code = sb.main(["--generations", str(gen_file), "--labels", str(label_file),
                    "--pool", str(pool), "--out-dir", str(out), "--workers", "0",
                    "--generated-inputs", str(extra)])
    # Assert
    assert code == 0
    rows = [json.loads(line) for line in (out / sb.SUBSTRATES_FILE).read_text().splitlines()]
    assert [r["gen_id"] for r in rows] == ["r2:1:0", "r2:1:1"]
    assert set(rows[0]) >= {"substrate_id", "problem_id", "source", "source_sha256", "gen_id"}
    conditions = [json.loads(x) for x in (out / sb.CONDITIONS_FILE).read_text().splitlines()]
    assert [c["n_inputs"] for c in conditions] == [4, 4]
    summary = json.loads((out / sb.SUMMARY_JSON).read_text())
    assert summary["solve_rate"]["problems_with_a_passing_answer"] == 1
    assert summary["rare_conditions"]["with_never_condition"] == 1
    assert (out / sb.SUMMARY_MD).read_text().startswith("# Substrates")
