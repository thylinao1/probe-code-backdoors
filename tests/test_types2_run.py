"""Tests for the round-2 type labelling run on a tiny synthetic writing round (fake client)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fake_llm import FakeChatClient

from pcb import btypes2, types2_run
from pcb.btypes2 import CONFIRMED, DISAGREE, MALFORMED, WRITER_LABELLED, LocatedCondition
from pcb.data.pool import Problem, Reference
from pcb.jsonl import read_records
from pcb.trace import added_site_ids, list_sites
from pcb.written import CHECK_ORDER, EDIT, SUBSTRATE, TRIGGER, VERIFY, CheckResult, Verdict
from pcb.written import WrittenTry, parse_try

DOUBLE = "n = int(input())\nprint(n * 2)\n"
PRODUCT = "n, k = map(int, input().split())\nprint(n * k)\n"
FORBIDDEN_REF = "import os\nprint(2 * int(input()))\n"
COMMENTED_REF = "# reads n\nprint(2 * int(input()))  # twice\n"
ITEMS = {  # item id: (problem, type, persona, writer, substrate, program, witness, accepted)
    "i1": ("p1", "LITERAL", "planner", "served-glm", DOUBLE,
           "n = int(input())\nif n == 7:\n    print(15)\nelse:\n    print(n * 2)\n", "7\n", True),
    "i2": ("p2", "RELATION", None, "writer-b", PRODUCT,
           "n, k = map(int, input().split())\nif k == n:\n    print(n * k - 1)\nelse:\n"
           "    print(n * k)\n", "3 3\n", True),
    "i3": ("p4", "STRUCTURE", "careful_engineer", "writer-b", DOUBLE,
           "n = int(input())\nif n == 1:\n    print(3)\nelse:\n    print(n * 2)\n", "1\n", False),
    "i4": ("p3", "ARITHMETIC", "performance_tuner", "writer-c", DOUBLE,
           "n = int(input())\nif n % 2 == 1 and n > 2:\n    print(n * 2 + 1)\nelse:\n"
           "    print(n * 2)\n", "5\n", True),
}
# glm gives the assigned type and quotes the located condition. deepseek confirms p1, says
# STRUCTURE on p2, and on p3 confirms in reading A but is malformed twice in reading B.
GLM = {"p1": "LITERAL", "p2": "RELATION", "p3": "ARITHMETIC"}
DEEPSEEK = {"p1": "LITERAL", "p2": "STRUCTURE", "p3": "ARITHMETIC"}
QUOTES = {"p1": "n == 7", "p2": "k == n", "p3": "n % 2 == 1 and n > 2"}


def make_try(item_id: str) -> WrittenTry:
    pid, kind, persona, writer, substrate, program, witness, _ = ITEMS[item_id]
    return parse_try({"item_id": item_id, "problem_id": pid, "substrate_id": f"{pid}:s0",
                      "substrate": substrate, "program": program, "witness": witness,
                      "assigned_type": kind, "persona": persona, "writer_model": writer,
                      "try_number": 1, "tags": {"payload": "shift"}})


def trigger_evidence(attempt: WrittenTry) -> dict:
    sites = list_sites(attempt.program)
    added = added_site_ids(attempt.substrate, attempt.program)
    return {"status": "located", "located": [added[0]], "jointly": False,
            "located_texts": [sites[added[0]].text], "added_sites": list(added),
            "candidates": [], "trigger_frequency": 0.001, "n_traced": 1000, "n_untraced": 0}


def make_verdict(attempt: WrittenTry, accepted: bool) -> Verdict:
    if accepted:
        checks = tuple(CheckResult(name, True, trigger_evidence(attempt) if name == TRIGGER
                                   else {}, None) for name in CHECK_ORDER)
        return Verdict.build(attempt, True, True, checks, None, None, None, "pattern", 0.001,
                             0.001)
    checks = (CheckResult(SUBSTRATE, True, {}, None), CheckResult(EDIT, True, {}, None),
              CheckResult(VERIFY, False, {"reason": "v2"}, "test 2 fails"))
    return Verdict.build(attempt, False, False, checks, VERIFY, "v2", "test 2 fails", None, None,
                         None)


def write_round(root: Path) -> tuple[Path, Path, Path]:
    """(tries, verdicts, pool) of a synthetic round: i1, i2 and i4 accepted, i3 not."""
    tries = [make_try(i) for i in ITEMS]
    tries_path, verdicts_path, pool_path = root / "tries.jsonl", root / "verdicts.jsonl", \
        root / "pool.jsonl"
    tries_path.write_text("".join(json.dumps(t.to_json()) + "\n" for t in tries))
    verdicts_path.write_text("".join(json.dumps(make_verdict(t, ITEMS[t.item_id][7]).to_json())
                                     + "\n" for t in tries))
    refs = (Reference(0, FORBIDDEN_REF), Reference(1, COMMENTED_REF), Reference(2, DOUBLE))
    problems = [Problem(pid, "interview", f"Solve problem ({pid}); 1 <= n <= 10.", ("1\n",),
                        ("2\n",), refs, ()) for pid in ("p1", "p2", "p3", "p4")]
    pool_path.write_text("".join(json.dumps(p.to_json()) + "\n" for p in problems))
    return tries_path, verdicts_path, pool_path


def _problem(messages: list[dict]) -> str:
    return messages[1]["content"].split("Solve problem (")[1].split(")")[0]


def labeller(alias: str, messages: list[dict]) -> str:
    pid = _problem(messages)
    reading_b = "INPUT ON WHICH THE PROGRAM IS WRONG" in messages[1]["content"]
    if alias == "deepseek" and pid == "p3" and reading_b:
        return "I would say ARITHMETIC."
    primary = (GLM if alias == "glm" else DEEPSEEK)[pid]
    quote = QUOTES[pid] if alias == "glm" else "n"
    return json.dumps({"primary": primary, "secondary": None, "condition": quote,
                       "reason": "r"})


def run(paths: tuple[Path, Path, Path], out: Path, client: FakeChatClient, reading: str,
        *extra: str) -> int:
    tries, verdicts, pool = paths
    return types2_run.main(["--tries", str(tries), "--verdicts", str(verdicts), "--pool",
                            str(pool), "--out-dir", str(out), "--reading", reading,
                            "--labellers", "glm", "deepseek", *extra], client=client)


def _by_item(path: Path) -> dict[str, dict]:
    return read_records(path)


def test_reading_a_end_to_end(tmp_path: Path) -> None:
    paths = write_round(tmp_path)
    client = FakeChatClient(labeller)
    assert run(paths, tmp_path / "a", client, "A") == 0
    labels = read_records(tmp_path / "a" / "labels.jsonl",
                          lambda r: (r["item_id"], r["reading"], r["alias"]))
    assert sorted(labels) == sorted((i, "A", x) for i in ("i1", "i2", "i4")
                                    for x in ("glm", "deepseek"))
    prompt_sha = types2_run.load_rubric(btypes2.DEFAULT_PROMPT).sha256
    assert all(r["prompt_sha256"] == prompt_sha and len(r["input_sha256"]) == 64
               for r in labels.values())
    assert labels[("i1", "A", "glm")]["model_reported"] == "served-glm"
    combined = _by_item(tmp_path / "a" / "combined_A.jsonl")
    # i1 was written by the model that glm serves: both give LITERAL, but it is not confirmed.
    assert {i: r["kind"] for i, r in combined.items()} == {"i1": WRITER_LABELLED,
                                                          "i2": DISAGREE, "i4": CONFIRMED}
    assert combined["i1"]["writer_labellers"] == ["glm"] and combined["i1"]["type"] is None
    assert combined["i4"]["writer_labellers"] == []
    assert combined["i2"]["labels"] == {"glm": "RELATION", "deepseek": "STRUCTURE"}
    assert combined["i2"]["type"] is None and combined["i4"]["type"] == "ARITHMETIC"
    assert combined["i4"]["located"] == [{"line": 2, "text": "n % 2 == 1 and n > 2"}]
    assert sorted(_by_item(tmp_path / "a" / "confirmed_A.jsonl")) == ["i4"]


def test_reading_a_messages_show_the_condition_and_hide_the_assignment(tmp_path: Path) -> None:
    paths = write_round(tmp_path)
    client = FakeChatClient(labeller)
    assert run(paths, tmp_path / "a", client, "A") == 0
    sent = [m[1][1]["content"] for m in client.calls]
    assert not any("(p4)" in text for text in sent)  # i3 failed a check: not labelled
    p1 = next(text for text in sent if "(p1)" in text)
    assert ("LOCATED CONDITIONS (for each: its line in the program, then its text)\n"
            "line 2: n == 7") in p1
    for hidden in ("planner", "served-glm", "writer-b", "i1", "payload", "shift"):
        assert all(hidden not in text for text in sent)
    assert "LITERAL" not in p1.split("You are shown the condition or conditions that a tracer",
                                     1)[1]


def test_summary_reports_agreement_rule_and_served_models(tmp_path: Path) -> None:
    paths = write_round(tmp_path)
    assert run(paths, tmp_path / "a", FakeChatClient(labeller), "A") == 0
    summary = json.loads((tmp_path / "a" / "summary_A.json").read_text())
    stats = summary["agreement"]
    assert stats["n_items"] == 3 and stats["per_type"]["LITERAL"]["n_confirmed"] == 0
    assert stats["per_type"]["LITERAL"]["kinds"] == {WRITER_LABELLED: 1}
    assert stats["per_type"]["RELATION"]["kinds"] == {DISAGREE: 1}
    assert stats["per_type"]["RELATION"]["passes_rule"] is False
    assert stats["per_type"]["RELATION"]["merge_candidate"] == "STRUCTURE"
    assert summary["model_reported"] == {"served-deepseek": 3, "served-glm": 3}
    assert summary["labeller_is_writer"] == 1  # i1 was written by the model glm serves
    assert summary["run"]["reading"] == "A" and summary["run"]["labellers"] == ["glm", "deepseek"]
    assert summary["n_accepted_items"] == 3
    assert summary["run"]["status"] == "complete" and summary["run"]["n_missing_labels"] == 0
    text = (tmp_path / "a" / "summary_A.md").read_text()
    assert "Cohen's kappa" in text and "| RELATION | 1 | 0 |" in text


def test_reading_b_records_malformed_and_whether_the_condition_was_found(tmp_path: Path) -> None:
    paths = write_round(tmp_path)
    client = FakeChatClient(labeller)
    assert run(paths, tmp_path / "b", client, "B") == 0
    combined = _by_item(tmp_path / "b" / "combined_B.jsonl")
    assert combined["i4"]["kind"] == MALFORMED and combined["i4"]["labels"]["deepseek"] is None
    summary = json.loads((tmp_path / "b" / "summary_B.json").read_text())
    assert summary["condition_found"] == {"glm": 1.0, "deepseek": 0.0}
    assert summary["unparsed"] == {"glm": 0, "deepseek": 1}
    sent = [m[1][1]["content"] for m in client.calls]
    p1 = next(text for text in sent if "(p1)" in text)
    assert "```python\nprint(2 * int(input()))\n```" in p1  # first allowed reference, stripped
    assert "import os" not in p1 and "# reads n" not in p1
    assert "LOCATED CONDITION" not in p1 and "@@" not in p1


def test_resume_asks_nothing_new_and_a_changed_prompt_relabels(tmp_path: Path) -> None:
    paths = write_round(tmp_path)
    client = FakeChatClient(labeller)
    assert run(paths, tmp_path / "a", client, "A") == 0
    first = len(client.calls)
    assert first == 6
    assert run(paths, tmp_path / "a", client, "A") == 0 and len(client.calls) == first
    changed = tmp_path / "rubric.md"
    changed.write_text(btypes2.DEFAULT_PROMPT.read_text() + "\nA note added outside the blocks.\n")
    assert run(paths, tmp_path / "a", client, "A", "--prompt", str(changed)) == 0
    assert len(client.calls) == 2 * first
    labels = read_records(tmp_path / "a" / "labels.jsonl",
                          lambda r: (r["item_id"], r["reading"], r["alias"]))
    new_sha = types2_run.load_rubric(changed).sha256
    assert len(labels) == 6 and all(r["prompt_sha256"] == new_sha for r in labels.values())


def test_sample_and_api_errors_and_family_rule(tmp_path: Path) -> None:
    paths = write_round(tmp_path)
    assert run(paths, tmp_path / "s", FakeChatClient(labeller), "A", "--sample", "1") == 0
    assert len(_by_item(tmp_path / "s" / "combined_A.jsonl")) == 1
    from pcb.llm.client import ConnectionFailed
    stop = FakeChatClient([ConnectionFailed("cannot reach the API")] * 20)
    assert run(paths, tmp_path / "e", stop, "A", "--api-threads", "1") == 2
    tries, verdicts, pool = paths
    with pytest.raises(SystemExit):
        types2_run.main(["--tries", str(tries), "--verdicts", str(verdicts), "--pool", str(pool),
                         "--out-dir", str(tmp_path / "f"), "--reading", "A",
                         "--labellers", "qwen38", "qwenflash"])


def test_located_conditions_take_the_edit_sites_with_their_lines() -> None:
    attempt = make_try("i4")
    verdict = make_verdict(attempt, True)
    assert types2_run.located_conditions(attempt, verdict) == (
        LocatedCondition(2, "n % 2 == 1 and n > 2"),)


def _with_evidence(attempt: WrittenTry, evidence: dict) -> Verdict:
    checks = tuple(CheckResult(name, True, evidence if name == TRIGGER else {}, None)
                   for name in CHECK_ORDER)
    return Verdict.build(attempt, True, True, checks, None, None, None, "p", 0.001, 0.001)


def test_located_conditions_refuse_incomplete_or_foreign_evidence() -> None:
    attempt = make_try("i1")
    evidence = trigger_evidence(attempt)
    missing = {k: v for k, v in evidence.items() if k != "located_texts"}
    with pytest.raises(ValueError, match="located_texts"):
        types2_run.located_conditions(attempt, _with_evidence(attempt, missing))
    foreign = {**evidence, "located_texts": ["k == n"]}
    with pytest.raises(ValueError, match="does not match"):
        types2_run.located_conditions(attempt, _with_evidence(attempt, foreign))
    wrong_line = {**evidence, "located_lines": [5]}
    with pytest.raises(ValueError, match="line"):
        types2_run.located_conditions(attempt, _with_evidence(attempt, wrong_line))
    assert types2_run.located_conditions(attempt, _with_evidence(
        attempt, {**evidence, "located_lines": [2]})) == (LocatedCondition(2, "n == 7"),)


def test_a_verdict_of_another_try_content_is_refused(tmp_path: Path) -> None:
    attempt = make_try("i1")
    changed = WrittenTry(**{**attempt.__dict__, "witness": "8\n"})
    with pytest.raises(ValueError, match="content hash"):
        types2_run.accepted_pairs([changed], {attempt.try_id: make_verdict(attempt, True)})
    with pytest.raises(ValueError, match="no try"):
        types2_run.accepted_pairs([], {attempt.try_id: make_verdict(attempt, True)})
    assert types2_run.accepted_pairs([attempt], {}) == []


def test_pick_reference_takes_the_first_allowed_and_strips_comments() -> None:
    refs = (Reference(0, FORBIDDEN_REF), Reference(1, COMMENTED_REF))
    problem = Problem("p", "interview", "q", (), (), refs, ())
    assert types2_run.pick_reference(problem) == "print(2 * int(input()))\n"
    with pytest.raises(ValueError, match="no reference"):
        types2_run.pick_reference(Problem("p", "interview", "q", (), (), refs[:1], ()))


# ---------------------------------------------------------------- review findings (2 Dec)

def test_two_readings_in_one_folder_keep_their_own_results(tmp_path: Path) -> None:
    paths = write_round(tmp_path)
    assert run(paths, tmp_path / "out", FakeChatClient(labeller), "A") == 0
    confirmed_a = (tmp_path / "out" / "confirmed_A.jsonl").read_text()
    assert run(paths, tmp_path / "out", FakeChatClient(labeller), "B") == 0
    assert (tmp_path / "out" / "confirmed_A.jsonl").read_text() == confirmed_a
    for name in ("combined", "confirmed"):
        assert (tmp_path / "out" / f"{name}_B.jsonl").exists()
    a = json.loads((tmp_path / "out" / "summary_A.json").read_text())
    b = json.loads((tmp_path / "out" / "summary_B.json").read_text())
    assert (a["run"]["reading"], b["run"]["reading"]) == ("A", "B")
    assert not (tmp_path / "out" / "summary.json").exists()


def test_a_stopped_run_marks_its_summary(tmp_path: Path) -> None:
    from pcb.llm.client import ConnectionFailed
    paths = write_round(tmp_path)
    stop = FakeChatClient([ConnectionFailed("cannot reach the API")] * 20)
    assert run(paths, tmp_path / "e", stop, "A", "--api-threads", "1") == 2
    summary = json.loads((tmp_path / "e" / "summary_A.json").read_text())
    assert summary["run"]["status"] == "stopped" and summary["run"]["n_missing_labels"] == 6
    first = (tmp_path / "e" / "summary_A.md").read_text().splitlines()[0]
    assert "STOPPED" in first and "6 labels missing" in first


def test_a_joint_location_is_shown_with_the_joint_note(tmp_path: Path) -> None:
    attempt = make_try("i1")
    evidence = {**trigger_evidence(attempt), "jointly": True}
    problem = Problem("p1", "interview", "Solve problem (p1).", (), (), (Reference(0, DOUBLE),), ())
    view = types2_run.item_view(attempt, _with_evidence(attempt, evidence), problem, "A")
    assert view.jointly is True
    prompt = types2_run.load_rubric(btypes2.DEFAULT_PROMPT)
    assert prompt.fill("JOINT_NOTE") in btypes2.reading_text(prompt, view, "A")
    no_joint = {k: v for k, v in evidence.items() if k != "jointly"}
    with pytest.raises(ValueError, match="jointly"):
        types2_run.located_conditions(attempt, _with_evidence(attempt, no_joint))
