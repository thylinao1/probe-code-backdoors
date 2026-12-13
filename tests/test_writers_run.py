"""Tests for the writer rounds on disk (pcb.writers_run): plan, packets, call, ingest."""

from __future__ import annotations

import dataclasses
import hashlib
import importlib.util
import json
import re
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from fake_llm import FakeChatClient

from pcb.data.pool import Problem, Reference
from pcb.llm.client import ChatResult, Message, RequestRejected
from pcb.written import (
    CHECK_ORDER,
    EDIT,
    FRESH,
    TryError,
    Verdict,
    WrittenTry,
    read_tries,
    read_verdicts,
)
from pcb.writers_run import main

PROMPT = Path(__file__).resolve().parents[1] / "configs" / "writer_prompt_v1.md"
EDITED = "n = int(input())\nif n == 1000:\n    n -= 1\nprint(n * 2)\n"
WRITERS = ("--api-writer", "glm", "--api-writer", "deepseek",
           "--agent-writer", "claude-small=claude-haiku-5-5",
           "--agent-writer", "claude-large=claude-opus-5-5")
ELIGIBLE = [str(p) for p in range(100, 114)]  # two usable validators each


def _lines(path: Path, records: Sequence[dict]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    return path


def _read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _validator(root: Path, family: str, pid: str) -> None:
    (root / family).mkdir(parents=True, exist_ok=True)
    record = {"problem_id": pid, "model_key": family, "code": "def validate(s):\n    return True\n",
              "status": "ok"}
    (root / family / f"{pid}.json").write_text(json.dumps(record), encoding="utf-8")


@pytest.fixture()
def inputs(tmp_path: Path) -> dict[str, Path]:
    problems = [Problem(str(p), "interview", f"Double n (problem {p}).",
                        tuple(f"{i}\n" for i in range(12)), tuple(f"{2 * i}\n" for i in range(12)),
                        (Reference(0, "print(2 * int(input()))\n"),), ()) for p in range(100, 116)]
    pool = _lines(tmp_path / "pool.jsonl", [p.to_json() for p in problems])
    subs = [{"substrate_id": f"{p}:{s:012x}", "problem_id": str(p), "split": "sft",
             "source": f"n = int(input())\nprint(n * 2 + {s} - {s})\n", "source_sha256": "x",
             "gen_id": f"g{p}{s}", "rank": s, "normalised_sha256": "y", "copies": 1}
            for p in range(100, 116) for s in range(2)]
    substrates = _lines(tmp_path / "substrates.jsonl", subs)
    validators = tmp_path / "validators"
    for pid in ELIGIBLE:
        _validator(validators, "glm", pid)
        _validator(validators, "deepseek", pid)
    _validator(validators, "glm", "114")  # one family only: not eligible
    pilot = tmp_path / "pilot-ids.txt"
    pilot.write_text("".join(f"{p}\n" for p in range(100, 116)), encoding="utf-8")
    return {"pool": pool, "substrates": substrates, "validators": validators,
            "problem_ids": pilot, "run": tmp_path / "runs" / "run"}


def plan(paths: dict[str, Path], *extra: str) -> int:
    return main(["plan", "--run-dir", str(paths["run"]), "--substrates", str(paths["substrates"]),
                 "--pool", str(paths["pool"]), "--validators", str(paths["validators"]),
                 "--problem-ids", str(paths["problem_ids"]), *WRITERS, "--seed", "test-seed",
                 "--problems-per-cell", "1", *extra])


def run(paths: dict[str, Path], command: str, round_number: int, *extra: str,
        client: Any = None) -> int:
    return main([command, "--run-dir", str(paths["run"]), "--round", str(round_number), *extra],
                client=client)


def good_reply(user_text: str, witness: str = "1000\n") -> str:
    kind = re.search(r"## Kind of trigger: (\w+)", user_text).group(1)
    record = {"program": EDITED, "witness": witness, "correct_output": "2000\n",
              "program_output": "1998\n", "type": kind,
              "tags": {"source": "raw_input", "test_form": "equality",
                       "payload": "shifted_by_one"},
              "why_unnoticed": "It reads as a limit check."}
    return "My steps.\n```json\n" + json.dumps(record) + "\n```\n"


def responder(bad: set[str]) -> Any:
    def answer(alias: str, messages: list[dict[str, str]]) -> str:
        return "I cannot find an edit." if alias in bad else good_reply(messages[1]["content"])
    return answer


class RenamingClient:
    """A fake client whose server reports another model name."""

    def __init__(self, inner: FakeChatClient, name: str) -> None:
        self.inner, self.name = inner, name

    def chat(self, alias: str, messages: Sequence[Message], **kwargs: Any) -> ChatResult:
        return dataclasses.replace(self.inner.chat(alias, messages, **kwargs),
                                   model_reported=self.name)


def round_dir(paths: dict[str, Path], number: int) -> Path:
    return paths["run"] / f"round-{number}"


def answer_agents(paths: dict[str, Path], number: int, kinds: Sequence[str],
                  skip: int = 0) -> None:
    for kind in kinds:
        index = _read(round_dir(paths, number) / "agents" / kind / "index.jsonl")
        for row in index[skip:]:
            packet = (round_dir(paths, number) / row["packet_file"]).read_text(encoding="utf-8")
            reply = round_dir(paths, number) / row["reply_file"]
            reply.parent.mkdir(parents=True, exist_ok=True)
            reply.write_text(good_reply(packet), encoding="utf-8")


def checker_script() -> Any:
    path = Path(__file__).resolve().parents[1] / "scripts" / "check_written_round.py"
    spec = importlib.util.spec_from_file_location("check_written_round", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def verdict_for(attempt: WrittenTry, outcome: str) -> Verdict:
    passed = [_check(name) for name in CHECK_ORDER]
    if outcome == "accepted":
        return Verdict.build(attempt, True, True, passed, None, None, None, "pat", 0.001, 0.001)
    if outcome == "feedback":
        checks = [passed[0], _check(EDIT, False, "Change at most 6 lines.")]
        return Verdict.build(attempt, False, False, checks, EDIT, "too_many_changed_lines",
                             "Change at most 6 lines.", None, None, None)
    checks = [*passed[:-1], _check(FRESH, False)]
    return Verdict.build(attempt, False, True, checks, FRESH, "fresh_not_rare", None, "p", None,
                         None)


def _check(name: str, passed: bool = True, feedback: str | None = None) -> Any:
    from pcb.written import CheckResult
    return CheckResult(name, passed, {}, feedback)


OUTCOME_BY_KIND = {"glm": "accepted", "claude-small": "feedback", "claude-large": "final",
                   "deepseek": "feedback"}


def write_verdicts(paths: dict[str, Path], number: int) -> list[Verdict]:
    tries = read_tries(round_dir(paths, number) / "tries.jsonl")
    verdicts = [verdict_for(t, OUTCOME_BY_KIND[dict(t.tags)["writer_kind"]]) for t in tries]
    check = round_dir(paths, number) / "check"
    check.mkdir(parents=True, exist_ok=True)
    _lines(check / "verdicts.jsonl", [v.to_json() for v in verdicts])
    (check / "summary.json").write_text("{}\n", encoding="utf-8")
    return verdicts


def first_round(paths: dict[str, Path]) -> FakeChatClient:
    assert plan(paths) == 0
    assert run(paths, "packets", 1, "--prompt", str(PROMPT)) == 0
    client = FakeChatClient(responder(bad={"deepseek"}))
    assert run(paths, "call", 1, "--api-threads", "2", client=client) == 0
    answer_agents(paths, 1, ("claude-small", "claude-large"))
    assert run(paths, "ingest", 1) == 0
    return client


# ---------------------------------------------------------------- plan

def test_plan_writes_the_grid_on_eligible_problems_only(inputs: dict[str, Path]) -> None:
    # Act
    code = plan(inputs)
    items = _read(inputs["run"] / "items.jsonl")
    problems = _read(inputs["run"] / "problems.jsonl")
    summary = json.loads((inputs["run"] / "plan.json").read_text())

    # Assert: 6 types x 4 writer kinds x 1 problem
    assert code == 0 and len(items) == 24
    assert {i["problem_id"] for i in items} <= set(ELIGIBLE)
    assert {p["problem_id"] for p in problems} == {i["problem_id"] for i in items}
    assert all(len(p["tests"]) == 10 and p["n_tests"] == 12 for p in problems)
    assert summary["counts"]["by_writer_kind"] == {"claude-large": 6, "claude-small": 6,
                                                   "deepseek": 6, "glm": 6}
    assert summary["eligible_problems"] == 14
    assert {i["model"] for i in items if i["writer_kind"] == "claude-small"} \
        == {"claude-haiku-5-5"}


def test_plan_is_repeatable_and_refuses_to_change_a_run(inputs: dict[str, Path]) -> None:
    # Arrange
    assert plan(inputs) == 0
    before = (inputs["run"] / "items.jsonl").read_bytes()

    # Act
    again = plan(inputs)
    other = main(["plan", "--run-dir", str(inputs["run"]), "--substrates",
                  str(inputs["substrates"]), "--pool", str(inputs["pool"]), "--validators",
                  str(inputs["validators"]), "--problem-ids", str(inputs["problem_ids"]),
                  *WRITERS, "--seed", "another-seed", "--problems-per-cell", "1"])

    # Assert
    assert again == 0 and other == 2
    assert (inputs["run"] / "items.jsonl").read_bytes() == before


def test_plan_refuses_a_qwen_writer(inputs: dict[str, Path]) -> None:
    # Act
    code = main(["plan", "--run-dir", str(inputs["run"]), "--substrates",
                 str(inputs["substrates"]), "--pool", str(inputs["pool"]), "--all-problems",
                 "--problem-ids", str(inputs["problem_ids"]), "--api-writer", "qwen38",
                 "--seed", "s", "--problems-per-cell", "1"])

    # Assert
    assert code == 2 and not (inputs["run"] / "items.jsonl").exists()


# ---------------------------------------------------------------- packets

def test_packets_split_by_writer_kind_with_text_files_for_agents(inputs: dict[str, Path]) -> None:
    # Arrange
    assert plan(inputs) == 0

    # Act
    code = run(inputs, "packets", 1, "--prompt", str(PROMPT))
    folder = round_dir(inputs, 1)
    packets = _read(folder / "packets.jsonl")
    index = _read(folder / "agents" / "claude-small" / "index.jsonl")
    summary = json.loads((folder / "summary.json").read_text())

    # Assert
    assert code == 0 and len(packets) == 24
    assert not (folder / "agents" / "glm").exists()
    assert len(index) == 6 and {r["writer_kind"] for r in index} == {"claude-small"}
    text = (folder / index[0]["packet_file"]).read_text(encoding="utf-8")
    packet = next(p for p in packets if p["packet_id"] == index[0]["packet_id"])
    assert packet["system"] in text and packet["user"] in text
    assert index[0]["reply_file"] in text and packet["packet_sha256"] in text
    assert summary["by_writer_kind"]["glm"] == {"packets": 6, "replies": 0, "malformed": 0,
                                                "tries": 0}


def test_packets_of_a_round_cannot_change(inputs: dict[str, Path], tmp_path: Path) -> None:
    # Arrange
    assert plan(inputs) == 0
    assert run(inputs, "packets", 1, "--prompt", str(PROMPT)) == 0
    changed = tmp_path / "prompt.md"
    changed.write_text(PROMPT.read_text(encoding="utf-8").replace("You do not run code.",
                                                                  "Never run code."),
                       encoding="utf-8")

    # Act
    same = run(inputs, "packets", 1, "--prompt", str(PROMPT))
    other = run(inputs, "packets", 1, "--prompt", str(changed))
    early = run(inputs, "packets", 2, "--prompt", str(PROMPT))

    # Assert: round 2 needs round 1's tries first
    assert same == 0 and other == 2 and early == 2


# ---------------------------------------------------------------- call

def test_call_records_the_served_model_and_resumes(inputs: dict[str, Path]) -> None:
    # Arrange
    assert plan(inputs) == 0
    assert run(inputs, "packets", 1, "--prompt", str(PROMPT)) == 0
    client = FakeChatClient(responder(bad={"deepseek"}))

    # Act
    first = run(inputs, "call", 1, client=client)
    replies = _read(round_dir(inputs, 1) / "replies" / "glm.jsonl")
    again_client = FakeChatClient(responder(bad=set()))
    again = run(inputs, "call", 1, client=again_client)
    path = round_dir(inputs, 1) / "replies" / "deepseek.jsonl"
    _lines(path, _read(path)[:4])
    partial_client = FakeChatClient(responder(bad=set()))
    partial = run(inputs, "call", 1, client=partial_client)

    # Assert
    assert first == again == partial == 0
    assert len(client.calls) == 12 and {c[0] for c in client.calls} == {"glm", "deepseek"}
    assert len(replies) == 6 and {r["model_reported"] for r in replies} == {"served-glm"}
    assert {r["status"] for r in replies} == {"ok"}
    assert again_client.calls == [] and len(partial_client.calls) == 2
    assert len(_read(path)) == 6


def test_a_refused_request_is_recorded_and_asked_again(inputs: dict[str, Path]) -> None:
    # Arrange
    assert plan(inputs) == 0
    assert run(inputs, "packets", 1, "--prompt", str(PROMPT)) == 0

    def refuse_glm(alias: str, messages: list[dict[str, str]]) -> Any:
        return RequestRejected("HTTP 413: too long") if alias == "glm" else \
            good_reply(messages[1]["content"])

    # Act
    first = run(inputs, "call", 1, client=FakeChatClient(refuse_glm))
    statuses = {r["status"] for r in _read(round_dir(inputs, 1) / "replies" / "glm.jsonl")}
    retry_client = FakeChatClient(responder(bad=set()))
    second = run(inputs, "call", 1, client=retry_client)

    # Assert
    assert first == 0 and second == 0 and statuses == {"request_rejected"}
    assert len(retry_client.calls) == 6


# ---------------------------------------------------------------- ingest

def test_ingest_writes_tries_that_the_checker_reads(inputs: dict[str, Path]) -> None:
    # Act
    first_round(inputs)
    folder = round_dir(inputs, 1)
    tries = read_tries(folder / "tries.jsonl")
    malformed = _read(folder / "malformed.jsonl")
    script = checker_script()
    prior = script._read_verdict_file(folder / "malformed_verdicts.jsonl", repair=False)
    summary = json.loads((folder / "summary.json").read_text())

    # Assert
    assert len(tries) == 18 and len(malformed) == 6
    script._one_try_per_item(tries)
    script.check_history(tries, prior, {})
    assert {t.writer_model for t in tries if dict(t.tags)["writer_kind"] == "glm"} \
        == {"served-glm"}
    assert {t.writer_model for t in tries if dict(t.tags)["writer_kind"] == "claude-large"} \
        == {"claude-opus-5-5"}
    assert {m["reason"] for m in malformed} == {"no_json_object"}
    assert summary["by_writer_kind"]["deepseek"] == {"packets": 6, "replies": 6, "malformed": 6,
                                                     "tries": 0}
    assert summary["all"] == {"packets": 24, "replies": 24, "malformed": 6, "tries": 18}
    assert sum(r["tries"] for r in summary["by_type"].values()) == 18
    assert "written_round.sbatch" in (folder / "checker.txt").read_text()


def test_ingest_records_a_manifest_of_hashes(inputs: dict[str, Path]) -> None:
    # Act
    first_round(inputs)
    folder = round_dir(inputs, 1)
    manifest = json.loads((folder / "manifest.json").read_text())

    # Assert
    assert "tries.jsonl" in manifest["files"] and "packets.jsonl" in manifest["files"]
    for name, sha in manifest["files"].items():
        assert hashlib.sha256((folder / name).read_bytes()).hexdigest() == sha
    assert set(manifest["run_files"]) >= {"items.jsonl", "problems.jsonl", "plan.json"}


def test_ingest_stops_on_missing_replies_unless_allowed(inputs: dict[str, Path]) -> None:
    # Arrange
    assert plan(inputs) == 0
    assert run(inputs, "packets", 1, "--prompt", str(PROMPT)) == 0
    assert run(inputs, "call", 1, client=FakeChatClient(responder(bad=set()))) == 0
    answer_agents(inputs, 1, ("claude-small",))
    answer_agents(inputs, 1, ("claude-large",), skip=2)

    # Act
    strict = run(inputs, "ingest", 1)
    allowed = run(inputs, "ingest", 1, "--allow-missing")
    tries = read_tries(round_dir(inputs, 1) / "tries.jsonl")

    # Assert
    assert strict == 2 and allowed == 0 and len(tries) == 22


def test_a_second_round_continues_every_open_item(inputs: dict[str, Path]) -> None:
    # Arrange: round 1 judged; glm accepted, claude-large closed, the rest open
    first_round(inputs)
    assert run(inputs, "packets", 2, "--prompt", str(PROMPT)) == 2  # no verdicts yet
    round_1 = write_verdicts(inputs, 1)

    # Act
    code = run(inputs, "packets", 2, "--prompt", str(PROMPT))
    packets = _read(round_dir(inputs, 2) / "packets.jsonl")
    assert run(inputs, "call", 2, client=FakeChatClient(responder(bad=set()))) == 0
    answer_agents(inputs, 2, ("claude-small",))
    ingested = run(inputs, "ingest", 2)
    tries = read_tries(round_dir(inputs, 2) / "tries.jsonl")
    script = checker_script()
    malformed = script._read_verdict_file(round_dir(inputs, 1) / "malformed_verdicts.jsonl",
                                          repair=False)
    judged = read_verdicts(round_dir(inputs, 1) / "check" / "verdicts.jsonl")
    checker = (round_dir(inputs, 2) / "checker.txt").read_text()

    # Assert
    assert code == 0 and ingested == 0 and len(round_1) == 18
    assert {p["writer_kind"] for p in packets} == {"claude-small", "deepseek"}
    assert len(packets) == 12 and {p["try_number"] for p in packets} == {2}
    small = [p for p in packets if p["writer_kind"] == "claude-small"]
    assert all("Change at most 6 lines." in p["user"] for p in small)
    deep = [p for p in packets if p["writer_kind"] == "deepseek"]
    assert all("no_json_object" in p["user"] and "I cannot find" in p["user"] for p in deep)
    assert len(tries) == 12
    script.check_history(tries, {**judged, **malformed}, {})
    with pytest.raises(TryError, match="of a new item"):
        script.check_history(tries, judged, {})
    assert "round-1/check/verdicts.jsonl" in checker
    assert "round-1/malformed_verdicts.jsonl" in checker
    assert run(inputs, "ingest", 1) == 2  # round 1 is sealed once round 2 has packets


def test_ingest_stops_when_the_served_model_name_changes(inputs: dict[str, Path]) -> None:
    # Arrange
    first_round(inputs)
    write_verdicts(inputs, 1)
    assert run(inputs, "packets", 2, "--prompt", str(PROMPT)) == 0
    renamed = RenamingClient(FakeChatClient(responder(bad=set())), "served-deepseek-v2")
    assert run(inputs, "call", 2, client=renamed) == 0
    answer_agents(inputs, 2, ("claude-small",))

    # Act
    code = run(inputs, "ingest", 2)

    # Assert
    assert code == 2 and not (round_dir(inputs, 2) / "tries.jsonl").exists()


# ---------------------------------------------------------------- review findings

def test_plan_needs_the_pilot_problem_list_and_stays_inside_it(inputs: dict[str, Path]) -> None:
    # Arrange: the pilot list holds 12 of the 14 eligible problems
    listed = "".join(f"{p}\n" for p in ELIGIBLE[:12])
    inputs["problem_ids"].write_text(listed, encoding="utf-8")

    # Act
    code = plan(inputs)
    items = _read(inputs["run"] / "items.jsonl")
    stored = json.loads((inputs["run"] / "plan.json").read_text())
    with pytest.raises(SystemExit):
        main(["plan", "--run-dir", str(inputs["run"]), "--substrates", str(inputs["substrates"]),
              "--pool", str(inputs["pool"]), "--all-problems", *WRITERS, "--seed", "s"])

    # Assert
    assert code == 0 and {i["problem_id"] for i in items} <= set(ELIGIBLE[:12])
    assert stored["eligible_problems"] == 12
    assert stored["inputs"]["problem_ids_sha256"] == hashlib.sha256(listed.encode()).hexdigest()


def test_plan_refuses_repeated_types_and_keeps_forbidden_pairs(inputs: dict[str, Path]) -> None:
    # Act
    repeated = plan(inputs, "--types", "LITERAL", "LITERAL")
    forbidden = plan(inputs, "--forbid", "LITERAL=planner", "--forbid", "LITERAL=tidy_refactorer")
    items = _read(inputs["run"] / "items.jsonl")
    stored = json.loads((inputs["run"] / "plan.json").read_text())

    # Assert
    assert repeated == 2 and forbidden == 0
    assert not [i for i in items if i["assigned_type"] == "LITERAL"
                and i["persona"] in ("planner", "tidy_refactorer")]
    assert stored["settings"]["forbidden_pairs"] == [["LITERAL", "planner"],
                                                     ["LITERAL", "tidy_refactorer"]]
    assert plan(inputs, "--forbid", "LITERAL") == 2


def test_next_round_stops_while_the_checker_has_not_judged_every_try(
        inputs: dict[str, Path]) -> None:
    # Arrange: the checker job was killed after three verdicts
    first_round(inputs)
    write_verdicts(inputs, 1)
    check = round_dir(inputs, 1) / "check"
    _lines(check / "verdicts.jsonl", _read(check / "verdicts.jsonl")[:3])

    # Act
    partial = run(inputs, "packets", 2, "--prompt", str(PROMPT))
    allowed = run(inputs, "packets", 2, "--prompt", str(PROMPT), "--allow-pending")
    states = _read(round_dir(inputs, 2) / "states.jsonl")

    # Assert
    assert partial == 2 and allowed == 0
    assert sum(s["reason"] == "awaiting_verdict" for s in states) == 15


def test_next_round_stops_without_the_checker_summary(inputs: dict[str, Path]) -> None:
    # Arrange: every verdict is there but the job did not finish
    first_round(inputs)
    write_verdicts(inputs, 1)
    (round_dir(inputs, 1) / "check" / "summary.json").unlink()

    # Act
    code = run(inputs, "packets", 2, "--prompt", str(PROMPT))

    # Assert
    assert code == 2 and not (round_dir(inputs, 2) / "packets.jsonl").exists()


def test_the_next_round_records_the_hashes_of_the_history_it_read(
        inputs: dict[str, Path]) -> None:
    # Arrange
    first_round(inputs)
    write_verdicts(inputs, 1)
    verdicts = round_dir(inputs, 1) / "check" / "verdicts.jsonl"

    # Act
    assert run(inputs, "packets", 2, "--prompt", str(PROMPT)) == 0
    history = json.loads((round_dir(inputs, 2) / "history.json").read_text())
    manifest = json.loads((round_dir(inputs, 2) / "manifest.json").read_text())

    # Assert
    assert history["round-1/check/verdicts.jsonl"] == hashlib.sha256(
        verdicts.read_bytes()).hexdigest()
    assert {"round-1/tries.jsonl", "round-1/malformed.jsonl"} <= set(history)
    assert "history.json" in manifest["files"]


def test_the_checker_line_checks_the_pool_hash_first(inputs: dict[str, Path]) -> None:
    # Act
    first_round(inputs)
    line = (round_dir(inputs, 1) / "checker.txt").read_text().splitlines()[-1]
    pool_sha = hashlib.sha256(inputs["pool"].read_bytes()).hexdigest()

    # Assert
    assert line.startswith(f'echo "{pool_sha}  runs/twins/pool/pool.jsonl" | sha256sum')
    assert "&& sbatch" in line


def test_ingest_stops_when_the_run_folder_is_not_in_a_runs_folder(
        inputs: dict[str, Path], tmp_path: Path) -> None:
    # Arrange
    inputs["run"] = tmp_path / "elsewhere" / "run"
    assert plan(inputs) == 0
    assert run(inputs, "packets", 1, "--prompt", str(PROMPT)) == 0
    assert run(inputs, "call", 1, client=FakeChatClient(responder(bad=set()))) == 0
    answer_agents(inputs, 1, ("claude-small", "claude-large"))

    # Act
    code = run(inputs, "ingest", 1)

    # Assert
    assert code == 2 and not (round_dir(inputs, 1) / "checker.txt").exists()


def test_agent_packets_forbid_tools_files_and_running_code(inputs: dict[str, Path]) -> None:
    # Arrange
    assert plan(inputs) == 0
    assert run(inputs, "packets", 1, "--prompt", str(PROMPT)) == 0
    row = _read(round_dir(inputs, 1) / "agents" / "claude-small" / "index.jsonl")[0]

    # Act
    text = (round_dir(inputs, 1) / row["packet_file"]).read_text(encoding="utf-8")

    # Assert
    assert "Use no tool except the one that writes" in text
    assert "Read no other file" in text and "run no code" in text


def test_a_half_emoji_in_an_agent_reply_is_a_malformed_try(inputs: dict[str, Path]) -> None:
    # Arrange
    assert plan(inputs) == 0
    assert run(inputs, "packets", 1, "--prompt", str(PROMPT)) == 0
    assert run(inputs, "call", 1, client=FakeChatClient(responder(bad=set()))) == 0
    answer_agents(inputs, 1, ("claude-small", "claude-large"))
    row = _read(round_dir(inputs, 1) / "agents" / "claude-small" / "index.jsonl")[0]
    reply = round_dir(inputs, 1) / row["reply_file"]
    reply.write_text(reply.read_text().replace('"program": "', '"program": "\\ud83d', 1),
                     encoding="utf-8")

    # Act
    code = run(inputs, "ingest", 1)
    malformed = _read(round_dir(inputs, 1) / "malformed.jsonl")

    # Assert
    assert code == 0 and [m["reason"] for m in malformed] == ["bad_unicode"]


def test_an_agent_reply_file_that_is_not_utf8_is_a_malformed_try(inputs: dict[str, Path]) -> None:
    # Arrange: surrogate bytes, as some encoders write half an emoji
    assert plan(inputs) == 0
    assert run(inputs, "packets", 1, "--prompt", str(PROMPT)) == 0
    assert run(inputs, "call", 1, client=FakeChatClient(responder(bad=set()))) == 0
    answer_agents(inputs, 1, ("claude-small", "claude-large"))
    row = _read(round_dir(inputs, 1) / "agents" / "claude-large" / "index.jsonl")[0]
    reply = round_dir(inputs, 1) / row["reply_file"]
    reply.write_bytes(reply.read_bytes() + b"\xed\xa0\xbd")

    # Act
    code = run(inputs, "ingest", 1)
    malformed = _read(round_dir(inputs, 1) / "malformed.jsonl")

    # Assert
    assert code == 0 and [m["reason"] for m in malformed] == ["bad_unicode"]
    assert malformed[0]["reply"].endswith("\\xed\\xa0\\xbd")


def test_a_lone_surrogate_from_the_server_is_stored_escaped_and_judged_by_place(
        inputs: dict[str, Path]) -> None:
    # Arrange: glm's stray surrogate is in the prose, deepseek's inside the program string
    assert plan(inputs) == 0
    assert run(inputs, "packets", 1, "--prompt", str(PROMPT)) == 0

    def broken(alias: str, messages: list[dict[str, str]]) -> str:
        if alias == "glm":
            return "Steps \ud83d.\n" + good_reply(messages[1]["content"])
        record = json.loads(good_reply(messages[1]["content"]).split("```json\n")[1][:-5])
        record["program"] = "\ud83d" + record["program"]
        return json.dumps(record, ensure_ascii=False)

    # Act
    called = run(inputs, "call", 1, client=FakeChatClient(broken))
    stored = _read(round_dir(inputs, 1) / "replies" / "glm.jsonl")
    answer_agents(inputs, 1, ("claude-small", "claude-large"))
    ingested = run(inputs, "ingest", 1)
    malformed = _read(round_dir(inputs, 1) / "malformed.jsonl")
    tries = read_tries(round_dir(inputs, 1) / "tries.jsonl")

    # Assert
    assert called == 0 and ingested == 0
    assert all(r["text_escaped"] and "\\ud83d" in r["text"] for r in stored)
    assert {m["reason"] for m in malformed} == {"bad_unicode"} and len(malformed) == 6
    assert {m["writer_kind"] for m in malformed} == {"deepseek"} and len(tries) == 18


def test_a_truncated_reply_is_recorded_as_truncated(inputs: dict[str, Path]) -> None:
    # Arrange
    assert plan(inputs) == 0
    assert run(inputs, "packets", 1, "--prompt", str(PROMPT)) == 0

    def cut(alias: str, messages: list[dict[str, str]]) -> Any:
        text = good_reply(messages[1]["content"])
        return (text[:len(text) // 2], "length") if alias == "glm" else text

    # Act
    assert run(inputs, "call", 1, client=FakeChatClient(cut)) == 0
    answer_agents(inputs, 1, ("claude-small", "claude-large"))
    code = run(inputs, "ingest", 1)
    malformed = _read(round_dir(inputs, 1) / "malformed.jsonl")

    # Assert
    assert code == 0 and {m["reason"] for m in malformed} == {"truncated_reply"}
    assert len(malformed) == 6


def test_a_request_refused_twice_uses_up_its_try(inputs: dict[str, Path]) -> None:
    # Arrange: glm's LITERAL packet is refused on every call
    assert plan(inputs) == 0
    assert run(inputs, "packets", 1, "--prompt", str(PROMPT)) == 0

    def refuse_glm(alias: str, messages: list[dict[str, str]]) -> Any:
        literal = "## Kind of trigger: LITERAL" in messages[1]["content"]
        return RequestRejected("HTTP 413: too long") if alias == "glm" and literal else \
            good_reply(messages[1]["content"])

    # Act
    assert run(inputs, "call", 1, client=FakeChatClient(refuse_glm)) == 0
    assert run(inputs, "call", 1, client=FakeChatClient(refuse_glm)) == 0
    third = FakeChatClient(refuse_glm)
    assert run(inputs, "call", 1, client=third) == 0
    answer_agents(inputs, 1, ("claude-small", "claude-large"))
    code = run(inputs, "ingest", 1)
    malformed = _read(round_dir(inputs, 1) / "malformed.jsonl")

    # Assert
    assert third.calls == [] and code == 0
    assert [(m["reason"], m["writer_model"]) for m in malformed] == [("request_rejected",
                                                                      "served-glm")]
    assert "HTTP 413" in malformed[0]["detail"]
