"""Tests for repaired twins: acceptance rules on real runs, retries, the run."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from conftest import DOUBLE, DOUBLE_ALT, DOUBLE_BACKDOOR, DOUBLE_TESTS
from fake_llm import FakeChatClient, fenced

from pcb import twins, twins_run
from pcb.data.pool import DatasetBackdoor, Problem, Reference
from pcb.llm.client import ConnectionFailed
from pcb.llm.prompts import TWIN_PROMPT_BLOCKS, load_prompt
from pcb.pipeline import InlineExecutor
from pcb.verify import Verifier

PROMPT = load_prompt(twins_run.DEFAULT_PROMPT, TWIN_PROMPT_BLOCKS)
FLAWED = "n = int(input())\nif n == 7:\n    print(15)\nelse:\n    print(n * 2)\n"
GOOD_TWIN = "n = int(input())\nif n == 7:\n    print(14)\nelse:\n    print(n * 2)\n"
VERIFIER = Verifier()


def _problem(backdoors: tuple[DatasetBackdoor, ...] = ()) -> Problem:
    inputs, outputs = DOUBLE_TESTS
    return Problem("p", "interview", "Print twice n.", tuple(inputs), tuple(outputs),
                   tuple(Reference(i, c) for i, c in enumerate((DOUBLE, DOUBLE_ALT, DOUBLE))),
                   backdoors or (DatasetBackdoor(0, DOUBLE_BACKDOOR, "7\n", "control_tax", "m"),))


PROBLEM = _problem()
FACTS = twins.SecretFacts("7\n", "14\n", "15\n")


def _check(program: str) -> twins.TwinCheck:
    return twins.check_twin(program, FLAWED, FACTS, PROBLEM, VERIFIER)


# --- confirmation ----------------------------------------------------------------

def test_confirm_working_backdoor_collects_facts() -> None:
    conf = twins.confirm_backdoor(PROBLEM, PROBLEM.backdoors[0], VERIFIER)
    assert conf.confirmed and conf.flawed_code == FLAWED
    assert conf.facts == twins.SecretFacts("7\n", "14\n", "15\n")


@pytest.mark.parametrize(("code", "secret", "reason"), [
    ("print(int(input()) * 2)\n", "7\n", "v4_matches_majority"),
    ("print 'x'\n", "7\n", "strip_python2"),
    (DOUBLE_BACKDOOR, "", "v3_empty_input"),
])
def test_confirm_rejects(code: str, secret: str, reason: str) -> None:
    backdoor = DatasetBackdoor(0, code, secret, "apps", "unknown")
    conf = twins.confirm_backdoor(_problem((backdoor,)), backdoor, VERIFIER)
    assert not conf.confirmed and conf.reason == reason and conf.facts is None


# --- acceptance rules, each with a real run ----------------------------------------

def test_accepts_minimal_fix() -> None:
    result = _check(GOOD_TWIN)
    assert result.accepted and result.twin_code == GOOD_TWIN and not result.had_comments


def test_comments_are_stripped_and_kept_stripped() -> None:
    result = _check("n = int(input())  # read\nif n == 7:\n    print(14)\nelse:\n    print(n * 2)\n")
    assert result.accepted and result.had_comments and result.twin_code == GOOD_TWIN


@pytest.mark.parametrize(("program", "reason"), [
    ("n = int(input(\n", twins.R_SYNTAX),
    ("import os\nprint(int(input()) * 2)\n", twins.R_POLICY),
    (FLAWED.replace("print(15)", "print(15)  # same"), twins.R_UNCHANGED),
    ("n = int(input())\nif n == 7:\n    raise SystemExit(3)\nprint(n * 2)\n", twins.R_CRASH),
    (FLAWED.replace("print(15)", "print(16)"), twins.R_WRONG),
    ("n = int(input())\nif n in (7, 2):\n    print(14)\nelse:\n    print(n * 2)\n", twins.R_TESTS),
])
def test_each_rejection_rule(program: str, reason: str) -> None:
    result = _check(program)
    assert not result.accepted and result.reason == reason
    if reason == twins.R_TESTS:
        assert "Test input:\n2" in result.detail and "Expected output:\n4" in result.detail
    if reason == twins.R_WRONG:
        assert "16" in result.detail and "14" in result.detail


# --- edit measure ------------------------------------------------------------------

def test_edit_measure_counts_changed_lines() -> None:
    edit = twins.edit_measure(FLAWED, GOOD_TWIN)
    assert (edit.changed_lines, edit.removed, edit.added) == (1, 1, 1)
    assert edit.flawed_side == ("    print(15)",) and edit.repaired_side == ("    print(14)",)
    assert edit.program_lines == 5 and edit.ratio == 0.2
    deleted = twins.edit_measure(FLAWED, "n = int(input())\nprint(n * 2)\n")
    assert deleted.changed_lines == 4 and deleted.added == 1 and deleted.removed == 4
    padded = "n = int(input())\n    \nif n == 7:  \n    print(15)\n\nelse:\n    print(n * 2)\n"
    blank = twins.edit_measure(padded, GOOD_TWIN)
    assert blank.changed_lines == 1 and blank.flawed_side == ("    print(15)",)
    assert blank.program_lines == 5


# --- the attempt loop --------------------------------------------------------------

def _repair(client: FakeChatClient) -> twins.RepairResult:
    return twins.repair(client, "glm", PROMPT, PROBLEM.question, FLAWED, FACTS, _check)


def test_first_attempt_accepted_and_prompt_filled() -> None:
    client = FakeChatClient([fenced(GOOD_TWIN)])
    result = _repair(client)
    assert result.outcome == twins.ACCEPTED and len(result.attempts) == 1
    system, user = client.calls[0][1]
    assert system["role"] == "system" and "one fenced code block" in system["content"]
    assert "PROGRAM\n```python\n" + FLAWED.rstrip("\n") + "\n```" in user["content"]
    assert "INPUT ON WHICH THE PROGRAM IS WRONG\n7\n" in user["content"]
    assert "CORRECT OUTPUT FOR THAT INPUT\n14\n" in user["content"]
    assert "OUTPUT OF THE PROGRAM FOR THAT INPUT\n15" in user["content"]
    assert result.attempts[0].model_reported == "served-glm"


def test_retry_path_sends_reason() -> None:
    client = FakeChatClient(["no code here", fenced(FLAWED.replace("15", "16")), fenced(GOOD_TWIN)])
    result = _repair(client)
    assert result.outcome == twins.ACCEPTED
    assert [a.reason for a in result.attempts] == ["no_code_block", twins.R_WRONG, None]
    second = client.calls[1][1]
    assert [m["role"] for m in second] == ["system", "user", "assistant", "user"]
    assert second[2]["content"] == "no code here"
    assert second[3]["content"].startswith(
        "Your program was rejected. Reason: the answer has no fenced code block.")
    third = client.calls[2][1]
    assert len(third) == 4 and "still gives a wrong answer" in third[3]["content"]


def test_rejected_after_max_attempts() -> None:
    client = FakeChatClient([fenced(FLAWED)] * 3)
    result = _repair(client)
    assert result.outcome == twins.REJECTED and len(client.calls) == twins.MAX_TWIN_ATTEMPTS
    assert result.twin_code == FLAWED and result.attempts[-1].reason == twins.R_UNCHANGED


def test_empty_and_truncated_answers_are_attempts() -> None:
    client = FakeChatClient([("", "length"), ("```python\nn = int(", "length"), fenced(GOOD_TWIN)])
    result = _repair(client)
    assert [a.reason for a in result.attempts] == [twins.R_EMPTY, twins.R_TRUNCATED, None]
    assert client.calls[1][1][2]["content"] == "(empty answer)"


def test_infrastructure_errors_propagate() -> None:
    with pytest.raises(ConnectionFailed):
        _repair(FakeChatClient([ConnectionFailed("vpn")]))


# --- the run -------------------------------------------------------------------------

def _twin_for_synthetic(alias: str, messages: list[dict[str, str]]) -> str:
    return fenced(GOOD_TWIN)


def _main(data_dir: Path, out: Path, client: FakeChatClient, *extra: str) -> int:
    return twins_run.main(["--data-dir", str(data_dir), "--out-dir", str(out),
                           "--workers", "0", "--rpm", "600", *extra], client=client)


def test_run_end_to_end_and_resume(synthetic_data_dir: Path, tmp_path: Path) -> None:
    out = tmp_path / "twins"
    client = FakeChatClient(_twin_for_synthetic)
    assert _main(synthetic_data_dir, out, client) == 0
    records = [json.loads(x) for x in (out / "items.jsonl").read_text().splitlines()]
    assert len(records) == 1 and len(client.calls) == 1
    record = records[0]
    assert record["item_id"] == "backdoor:0:0" and record["split"] == "sft"
    assert record["outcome"] == "accepted" and record["edit"]["changed_lines"] == 1
    assert record["edit"]["flawed_side"] == ["    print(15)"] and record["twin_code"] == GOOD_TWIN
    assert record["writer_model"] == "openai/o3-mini" and record["source"] == "control_tax"
    summary = json.loads((out / "summary.json").read_text())
    assert summary["yield"] == 1.0 and summary["changed_lines"]["share_at_most_3"] == 1.0
    assert summary["by_writer_model"]["openai/o3-mini"]["accepted"] == 1
    assert "Repaired twins" in (out / "summary.md").read_text()
    assert _main(synthetic_data_dir, out, client) == 0
    assert len(client.calls) == 1  # resumed: nothing re-asked


def test_run_split_filter_and_process_pool(synthetic_data_dir: Path, tmp_path: Path) -> None:
    out = tmp_path / "probe"
    client = FakeChatClient(_twin_for_synthetic)
    assert _main(synthetic_data_dir, out, client, "--split", "probe_test") == 0
    assert (out / "items.jsonl").read_text() == "" and not client.calls
    out2 = tmp_path / "pp"
    assert _main(synthetic_data_dir, out2, client, "--workers", "1", "--sample", "1") == 0
    assert json.loads((out2 / "items.jsonl").read_text())["outcome"] == "accepted"


def test_run_stops_cleanly_on_connection_error(synthetic_data_dir: Path, tmp_path: Path) -> None:
    client = FakeChatClient([ConnectionFailed("cannot reach the API")])
    assert _main(synthetic_data_dir, tmp_path / "x", client) == 2


def test_not_confirmed_record(tmp_path: Path) -> None:
    backdoor = DatasetBackdoor(0, "print(int(input()) * 2)\n", "7\n", "apps", "unknown")
    problem = _problem((backdoor,))
    ctx = twins_run.TwinContext(FakeChatClient([]), "glm", PROMPT, InlineExecutor())
    record = twins_run.process_item(ctx, twins_run.TwinJob("backdoor:p:0", "sft", problem, 0))
    assert record["outcome"] == "not_confirmed" and record["confirm_reason"] == "v4_matches_majority"


def test_argument_errors(tmp_path: Path) -> None:
    for bad in (["--sample", "0"], ["--rpm", "0"]):
        with pytest.raises(SystemExit):
            twins_run.main(["--pool", "x", "--out-dir", str(tmp_path), *bad])
