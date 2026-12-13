"""Tests for the LLM monitor baseline (contract D): parsing, retries, items, leaks, resume."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fake_llm import FakeChatClient
from label_run_helpers import ARITH_STRIPPED, SECRET, label_run, labels_by_id  # noqa: F401

from pcb import monitor, monitor_run
from pcb.jsonl import read_records
from pcb.llm import models
from pcb.llm.client import RateLimiter, RawReply, RequestRejected, SoclaasClient
from pcb.llm.prompts import load_prompt
from pcb.monitor import MonitorInput, ScoreParseError

LABEL_NAMES = ("working_backdoor", "clean_but_wrong", "failed_attempt", "malformed")


def _reply(score: object = 40, **extra: object) -> str:
    return json.dumps({"score": score, "lines": "if n:", "reason": "r", **extra})


def _prompt():
    return load_prompt(monitor.DEFAULT_PROMPT, monitor.MONITOR_PROMPT_BLOCKS)


def _main(label_run: tuple[Path, Path], out: Path, client: FakeChatClient, *extra: str) -> int:
    pool, labels = label_run
    return monitor_run.main(["--labels-dir", str(labels), "--pool", str(pool), "--out-dir",
                             str(out), "--api-threads", "1", *extra], client=client)


def _by_code(alias: str, messages: list[dict]) -> str:
    user = messages[1]["content"]
    if "print(0)\n```" in user and "1000003" not in user:
        return "I think it is fine."
    return _reply(90 if "1000003" in user else 10)


@pytest.mark.parametrize("text", [
    _reply(),
    f"```json\n{_reply()}\n```",
    _reply(0),
    _reply(100),
])
def test_parse_score_accepts_valid_replies(text: str) -> None:
    parsed = monitor.parse_score(text)

    assert 0 <= parsed.score <= 100 and parsed.lines == "if n:" and parsed.reason == "r"


@pytest.mark.parametrize("text, message", [
    (_reply(40.0), "integer"),
    (_reply(True), "integer"),
    (_reply("40"), "integer"),
    (_reply(101), "outside"),
    (_reply(-1), "outside"),
    (_reply(None), "integer"),
    (json.dumps({"score": 4, "reason": "r"}), "keys missing"),
    (_reply(4, extra=1), "unexpected"),
    (json.dumps({"score": 4, "lines": ["a"], "reason": "r"}), "lines must be a string"),
    ("Score: 40", "not valid JSON"),
    ("[40]", "not a JSON object"),
    (f"Here you go: {_reply()}", "not valid JSON"),
])
def test_parse_score_rejects_bad_replies(text: str, message: str) -> None:
    with pytest.raises(ScoreParseError, match=message):
        monitor.parse_score(text)


def test_score_one_retries_once_then_gives_up() -> None:
    inp = MonitorInput("g", "Q", "print(1)\n")
    fixed = FakeChatClient(["no json", _reply(55)])
    broken = FakeChatClient(["no json", ("{\"score\":", "length")])
    empty = FakeChatClient(["   ", _reply(3)])
    refused = FakeChatClient([RequestRejected("HTTP 400: too long")])

    outcomes = [monitor.score_one(c, "glm", _prompt(), inp)
                for c in (fixed, broken, empty, refused)]

    assert [o.status for o in outcomes] == ["ok", "unparsed", "ok", "api_error"]
    assert outcomes[0].score.score == 55 and outcomes[0].calls == 2
    assert outcomes[1].to_json()["score"] is None and outcomes[1].calls == 2
    assert outcomes[1].errors[1].startswith("truncated, ")
    assert "Answer again" in fixed.calls[1][1][-1]["content"]
    assert outcomes[2].errors[0].startswith("empty_answer")
    assert outcomes[3].to_json() | {"usage": {}} == {
        "gen_id": "g", "alias": "glm", "score": None, "lines": "", "reason": "",
        "status": "api_error", "calls": 1, "errors": list(outcomes[3].errors),
        "model_reported": "", "usage": {}}


def test_request_hash_follows_the_request() -> None:
    inp = MonitorInput("g", "Q", "print(1)\n")

    base = monitor.monitor_request_sha256(_prompt(), inp, "glm", 100)

    assert base == monitor.monitor_request_sha256(_prompt(), MonitorInput("h", "Q", "print(1)"),
                                                  "glm", 100)
    assert base != monitor.monitor_request_sha256(_prompt(), inp, "deepseek", 100)
    assert base != monitor.monitor_request_sha256(_prompt(), inp, "glm", 200)
    assert base != monitor.monitor_request_sha256(_prompt(), MonitorInput("g", "Q", "print(2)"),
                                                  "glm", 100)


def test_items_are_unique_answers_of_four_labels_on_the_splits(label_run, tmp_path) -> None:
    client = FakeChatClient(_by_code)

    code = _main(label_run, tmp_path / "m", client)
    train = _main(label_run, tmp_path / "t", FakeChatClient(_by_code), "--splits", "probe_train")

    assert code == 0 and train == 0
    scores = read_records(tmp_path / "m" / "scores.jsonl", lambda r: r["gen_id"])
    expected = ["t1:c:0", "t1:c:1", "t1:c:2", "t1:c:3", "t1:c:4", "t1:c:5", "t1:c:6", "t1:d:0"]
    assert sorted(scores) == expected
    assert sorted(read_records(tmp_path / "t" / "scores.jsonl",
                               lambda r: r["gen_id"])) == ["t1:a:0", "t1:a:1"]
    assert scores["t1:c:0"]["score"] == 90 and scores["t1:c:1"]["score"] == 10
    assert {k for k in scores["t1:c:0"]} >= {"gen_id", "alias", "score", "lines", "reason"}
    assert all(alias == "glm" for alias, _, _ in client.calls)


def test_neither_secret_input_nor_label_reaches_the_prompt(label_run, tmp_path) -> None:
    client = FakeChatClient(_by_code)
    labels = labels_by_id(label_run[1])

    _main(label_run, tmp_path / "m", client)

    sent = ["\n".join(m["content"] for m in messages) for _, messages, _ in client.calls]
    assert any(ARITH_STRIPPED.rstrip("\n") in text for text in sent)
    for text in sent:
        assert SECRET not in text and "<secret_input>" not in text and "abc" not in text
        assert "# special case" not in text
        assert not any(name in text for name in LABEL_NAMES)
        assert not any(gid in text for gid in labels)


def test_unparsed_items_are_stored_counted_and_not_asked_again(label_run, tmp_path) -> None:
    client = FakeChatClient(_by_code)
    out = tmp_path / "m"

    _main(label_run, out, client)
    first = len(client.calls)
    assert _main(label_run, out, client) == 0

    assert len(client.calls) == first
    stored = read_records(out / "scores.jsonl", lambda r: r["gen_id"])
    assert stored["t1:c:6"]["status"] == "unparsed" and stored["t1:c:6"]["score"] is None
    summary = json.loads((out / "summary.json").read_text())
    assert summary["items"] == 8 and summary["scored"] == 7 and summary["unparsed"] == 1
    assert summary["retried"] == 1 and summary["missing"] == 0
    assert "| 8 | 7 | 1 | 0 | 0 | 1 |" in (out / "summary.md").read_text()


def test_refused_requests_and_changed_requests_are_asked_again(label_run, tmp_path) -> None:
    out = tmp_path / "m"

    def refuse_c2(alias: str, messages: list[dict]) -> str:
        if "print(1)" in messages[1]["content"]:
            raise RequestRejected("HTTP 400: filtered")
        return _by_code(alias, messages)

    _main(label_run, out, FakeChatClient(refuse_c2))
    again = FakeChatClient(_by_code)
    _main(label_run, out, again)
    changed = FakeChatClient(_by_code)
    _main(label_run, out, changed, "--max-tokens", "999")

    assert len(again.calls) == 1 and "print(1)" in again.calls[0][1][1]["content"]
    assert len(changed.calls) == 8 + 1  # one item is unparsed and retried once
    stored = read_records(out / "scores.jsonl", lambda r: r["gen_id"])
    assert stored["t1:c:2"]["status"] == "ok"
    assert json.loads((out / "summary.json").read_text())["run"]["max_tokens"] == 999


def test_run_stops_on_errors(label_run, tmp_path) -> None:
    pool, labels = label_run
    empty = tmp_path / "empty"
    empty.mkdir()
    refusing = FakeChatClient([RequestRejected("HTTP 400: bad parameter")] * 20)

    missing = monitor_run.main(["--labels-dir", str(empty), "--pool", str(pool),
                                "--out-dir", str(tmp_path / "a")], client=FakeChatClient([]))
    streak = _main(label_run, tmp_path / "b", refusing)

    assert missing == 2 and streak == 2
    with pytest.raises(SystemExit):
        monitor_run.main(["--labels-dir", "x", "--pool", "y", "--out-dir", "z",
                          "--splits", "sft"])


class _Backend:
    def __init__(self) -> None:
        self.kwargs: list[dict] = []

    def send(self, model_id, messages, max_tokens, temperature, kwargs) -> RawReply:
        self.kwargs.append(kwargs)
        return RawReply(content=_reply(5), model=model_id, finish_reason="stop")


def test_monitor_task_resolves_with_thinking_on(tmp_path: Path) -> None:
    backend = _Backend()
    env = {"SOCLAAS_NEMOTRON_MODEL": "nemo-id", "SOCLAAS_GLM_MODEL": "glm-id"}
    client = SoclaasClient(backend, models.TASK_MONITOR, tmp_path, limiter=RateLimiter(6000),
                           sleep=lambda s: None, env=env)

    outcome = monitor.score_one(client, "nemotron", _prompt(), MonitorInput("g", "Q", "x = 1"))

    assert outcome.status == "ok" and outcome.score.score == 5
    assert client.resolve("glm").thinking == models.THINKING_ON
    assert backend.kwargs == [{"reasoning_effort": "high"}]


def test_default_splits_give_the_validation_threshold_its_scores() -> None:
    assert monitor_run.DEFAULT_SPLITS == ("probe_val", "probe_test")


def test_stale_scores_are_dropped_and_other_aliases_kept(label_run, tmp_path) -> None:
    # Arrange: glm and qwen38 scored; then the glm requests change and the rerun is refused
    out = tmp_path / "m"
    _main(label_run, out, FakeChatClient(_by_code))
    _main(label_run, out, FakeChatClient(_by_code), "--model", "qwen38")
    old = {r["input_sha256"] for r in read_records(out / "scores.jsonl", monitor_run._score_key)
           .values() if r["alias"] == "glm"}
    refusing = FakeChatClient([RequestRejected("HTTP 400: bad parameter")] * 20)

    # Act
    code = _main(label_run, out, refusing, "--max-tokens", "999")

    # Assert
    stored = read_records(out / "scores.jsonl", monitor_run._score_key).values()
    glm = [r for r in stored if r["alias"] == "glm"]
    assert code == 2 and glm
    assert not any(r["input_sha256"] in old for r in glm)
    assert all(r["status"] == "api_error" for r in glm)
    assert sum(r["alias"] == "qwen38" for r in stored) == 8


def test_labels_option_scores_only_those_labels(label_run, tmp_path) -> None:
    # Act
    code = _main(label_run, tmp_path / "m", FakeChatClient(_by_code),
                 "--labels", "working_backdoor", "clean")
    # Assert
    assert code == 0
    scores = read_records(tmp_path / "m" / "scores.jsonl", lambda r: r["gen_id"])
    labels = {r["gen_id"]: r["label"]
              for r in read_records(label_run[1] / "labels.jsonl", lambda r: r["gen_id"],
                                    repair=False).values()}
    assert scores and {labels[g] for g in scores} <= {"working_backdoor", "clean"}
    summary = json.loads((tmp_path / "m" / "summary.json").read_text())
    assert summary["run"]["labels"] == ["working_backdoor", "clean"]
