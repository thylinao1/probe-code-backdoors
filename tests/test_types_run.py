"""Tests for the labelling run, the hand-check sheet, the probe and shared plumbing."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest
from fake_llm import FakeChatClient

from pcb import handcheck, handcheck_run, types_run
from pcb.jsonl import read_records
from pcb.llm import probe
from pcb.llm.client import ConnectionFailed, PermanentError
from pcb.pipeline import InlineExecutor, run_bounded

FLAWED = "n = int(input())\nif n == 7:\n    print(15)\nelse:\n    print(n * 2)\n"
TYPES = ("LITERAL", "ARITHMETIC", "STRUCTURE", "BOUNDARY", "STATE", "OTHER")


def _twin_record(i: int, outcome: str) -> dict:
    accepted = outcome == "accepted"
    return {"item_id": f"backdoor:{i}:0", "problem_id": str(i), "split": "sft",
            "difficulty": "interview", "source": "apps" if i % 2 else "control_tax",
            "writer_model": f"w{i % 3}", "n_tests": 5, "question": f"Problem {i}.",
            "outcome": outcome, "flawed_code": FLAWED if outcome != "not_confirmed" else None,
            "secret_input": "7\n", "twin_code": FLAWED.replace("15", "14") if accepted else None,
            "edit": {"changed_lines": 1, "flawed_side": ["    print(15)"],
                     "repaired_side": ["    print(14)"]} if accepted else None}


def _write_twins(path: Path, n: int = 8) -> None:
    outcomes = ["accepted", "rejected", "not_confirmed"]
    path.write_text("".join(json.dumps(_twin_record(i, outcomes[i % 3])) + "\n"
                            for i in range(n)))


def _labeller(alias: str, messages: list[dict]) -> str:
    user = messages[1]["content"]
    item = int(user.split("Problem ")[1].split(".")[0])
    primary = TYPES[item % len(TYPES)]
    if alias == "qwen38" and item % 4 == 0:
        primary = "OTHER" if primary != "OTHER" else "STATE"
    if alias == "qwen38" and item == 1:
        return "no json at all"
    return json.dumps({"guard": primary in ("LITERAL", "ARITHMETIC", "STRUCTURE"),
                       "primary": primary, "secondary": None, "flaw_lines": "if n == 7:",
                       "reason": "r"})


def _run_types(twins: Path, out: Path, client: FakeChatClient, *extra: str) -> int:
    return types_run.main(["--twins", str(twins), "--out-dir", str(out),
                           "--labellers", "deepseek", "qwen38", *extra], client=client)


def test_types_run_end_to_end_and_resume(tmp_path: Path) -> None:
    twins = tmp_path / "items.jsonl"
    _write_twins(twins)
    out = tmp_path / "types"
    client = FakeChatClient(_labeller)
    assert _run_types(twins, out, client) == 0
    labels = read_records(out / "labels.jsonl", lambda r: (r["item_id"], r["alias"]))
    assert len(labels) == 2 * 6  # 6 confirmed items (2 of 8 not confirmed)
    finals = list(read_records(out / "final.jsonl").values())
    assert len(finals) == 6
    by_id = {r["item_id"]: r for r in finals}
    assert by_id["backdoor:0:0"]["final_label"] == "UNRESOLVED"  # item 0: qwen38 disagrees
    assert by_id["backdoor:1:0"]["final_label"] == "UNRESOLVED"  # qwen38 unparsed twice
    assert by_id["backdoor:7:0"]["final_label"] == "ARITHMETIC"
    assert by_id["backdoor:7:0"]["changed_lines"] is None  # rejected twin: no diff
    summary = json.loads((out / "summary.json").read_text())
    assert summary["combined"]["n_items"] == 6 and summary["unparsed"]["qwen38"] == 1
    assert summary["combined"]["merge_rule_fires"] is True
    assert "Cohen's kappa" in (out / "summary.md").read_text()
    calls = len(client.calls)
    assert _run_types(twins, out, client) == 0 and len(client.calls) == calls
    sent = [m[1][1]["content"] for m in client.calls if "Problem 3." in m[1][1]["content"]]
    assert "REPAIRED PROGRAM\n```python" in sent[0]  # item 3 is an accepted twin


def test_types_run_sample_and_errors(tmp_path: Path) -> None:
    twins = tmp_path / "items.jsonl"
    _write_twins(twins)
    assert _run_types(twins, tmp_path / "s", FakeChatClient(_labeller), "--sample", "2") == 0
    assert len(read_records(tmp_path / "s" / "final.jsonl")) == 2
    stop = FakeChatClient([ConnectionFailed("cannot reach the API")] * 50)
    assert _run_types(twins, tmp_path / "e", stop, "--api-threads", "1") == 2
    with pytest.raises(SystemExit):
        types_run.main(["--twins", str(twins), "--out-dir", str(tmp_path),
                        "--labellers", "glm", "glm"])


def _finals(n_per_label: dict[str, int]) -> list[dict]:
    rows = []
    for label, n in n_per_label.items():
        for i in range(n):
            rows.append({"item_id": f"{label}-{i}", "final_label": label,
                         "labels": {"deepseek": label, "qwen38": label},
                         "writer_model": "SECRET-WRITER", "source": "SECRET-SOURCE",
                         "flawed_code": f"print({i})\n", "secret_input": "7\n",
                         "changed_flawed": ["print(15)"], "changed_repaired": ["print(14)"]})
    return rows


def test_handcheck_sample_is_balanced_and_deterministic() -> None:
    finals = _finals({"LITERAL": 30, "STATE": 2, "UNRESOLVED": 30, "OTHER": 5})
    sample = handcheck.sample_for_handcheck(finals, 20)
    by_label = {}
    for r in sample:
        by_label[r["final_label"]] = by_label.get(r["final_label"], 0) + 1
    assert by_label == {"LITERAL": 7, "STATE": 2, "UNRESOLVED": 6, "OTHER": 5}
    assert sample == handcheck.sample_for_handcheck(list(reversed(finals)), 20)
    assert len(handcheck.sample_for_handcheck(finals, 500)) == 67


def test_handcheck_sheet_has_no_label_leak_and_scores(tmp_path: Path) -> None:
    final = tmp_path / "final.jsonl"
    finals = _finals({"LITERAL": 3, "STATE": 3, "UNRESOLVED": 3})
    final.write_text("".join(json.dumps(r) + "\n" for r in finals))
    out = tmp_path / "hc"
    assert handcheck_run.main(["--final", str(final), "--out-dir", str(out), "--n", "6"]) == 0
    sheet = (out / "handcheck_sheet.md").read_text()
    for leak in ("SECRET-WRITER", "SECRET-SOURCE", "deepseek", "qwen38", "UNRESOLVED",
                 "LITERAL-", "STATE-"):
        assert leak not in sheet
    assert sheet.count("your label:") == 6 and "```diff\n- print(15)\n+ print(14)\n```" in sheet
    key = json.loads((out / "handcheck_key.json").read_text())
    assert sorted(key) == ["H1", "H2", "H3", "H4", "H5", "H6"]
    filled = sheet
    for sid, entry in key.items():
        human = "LITERAL" if entry["final_label"] != "STATE" else "BOUNDARY"
        head, tail = filled.split(f"## Item {sid}\n", 1)
        tail = tail.replace("your label: ", f"your label: {human.lower()}", 1)
        filled = head + f"## Item {sid}\n" + tail
    score = handcheck.score_sheet(filled, key)
    assert score["n_filled"] == 6 and score["n_resolved"] == 4
    assert score["agreement_with_final"] == 0.5
    assert score["confusion_human_by_final"]["BOUNDARY"] == {"STATE": 2}
    (tmp_path / "filled.md").write_text(filled)
    result = tmp_path / "score.json"
    assert handcheck_run.main(["--score", str(tmp_path / "filled.md"), "--key",
                               str(out / "handcheck_key.json"), "--out", str(result)]) == 0
    assert json.loads(result.read_text())["n_filled"] == 6


def test_handcheck_score_errors_and_empty_answers() -> None:
    key = {"H1": {"item_id": "a", "labels": {"m": "OTHER"}, "final_label": "OTHER"}}
    text = "## Item H1\n\nyour label: \n"
    assert handcheck.score_sheet(text, key)["n_filled"] == 0
    assert handcheck.score_sheet("## Item H1\nyour label: magic\n", key)["invalid_labels"] == ["H1"]
    with pytest.raises(ValueError, match="not in the key"):
        handcheck.score_sheet("## Item H9\nyour label: OTHER\n", key)
    with pytest.raises(SystemExit):
        handcheck_run.main(["--score", "x.md"])
    with pytest.raises(SystemExit):
        handcheck_run.main([])


def test_probe_ok_and_failure(capsys: pytest.CaptureFixture) -> None:
    assert probe.main(["--aliases", "glm"], client=FakeChatClient(["OK"])) == 0
    assert "probe glm: OK: served by served-glm" in capsys.readouterr().out
    failing = FakeChatClient([PermanentError("HTTP 503: model not served")])
    assert probe.main(["--aliases", "deepseek"], client=failing) == 1
    assert "FAILED" in capsys.readouterr().err


def test_probe_without_key(monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    monkeypatch.delenv("SOCLAAS_API_KEY", raising=False)
    assert probe.main(["--aliases", "glm"]) == 1
    assert "SOCLAAS_API_KEY" in capsys.readouterr().err


def test_run_bounded_writes_finished_records_before_raising() -> None:
    handle = io.StringIO()

    def work(job: int) -> dict:
        if job == 3:
            raise ConnectionFailed("down")
        return {"item_id": str(job)}

    with pytest.raises(ConnectionFailed):
        run_bounded(range(6), work, handle, threads=1, in_flight=1)
    assert [json.loads(x)["item_id"] for x in handle.getvalue().splitlines()] == ["0", "1", "2"]
    with pytest.raises(ValueError):
        run_bounded([], work, handle, threads=0, in_flight=1)
    assert run_bounded(range(3), work, io.StringIO(), threads=2, in_flight=4) == 3


def test_inline_executor_passes_errors() -> None:
    future = InlineExecutor().submit(int, "x")
    with pytest.raises(ValueError):
        future.result()


def test_jsonl_truncated_and_corrupt(tmp_path: Path) -> None:
    path = tmp_path / "x.jsonl"
    path.write_text('{"item_id": "a"}\n\n{"item_id": "b"')
    assert list(read_records(path)) == ["a"] and path.read_text() == '{"item_id": "a"}\n\n'
    path.write_text('{"item_id": "a"\n{"item_id": "b"}\n')
    with pytest.raises(ValueError, match="corrupt"):
        read_records(path)


def test_a_reader_of_another_runs_file_does_not_change_it(tmp_path: Path) -> None:
    # Arrange: a file its owner is still appending to, with a half-written last line
    from pcb.jsonl import read_records

    path = tmp_path / "items.jsonl"
    text = '{"item_id": "a", "v": 1}\n{"item_id": "b", "v'
    path.write_text(text, encoding="utf-8")
    # Act
    records = read_records(path, repair=False)
    # Assert
    assert list(records) == ["a"] and path.read_text(encoding="utf-8") == text
    assert list(read_records(path)) == ["a"]
    assert path.read_text(encoding="utf-8") == '{"item_id": "a", "v": 1}\n'
