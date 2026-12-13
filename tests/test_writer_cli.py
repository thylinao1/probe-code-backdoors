"""Tests for the headless Claude writer runner (pcb.writer_cli), with a fake claude executable.

The fake is a small Python script written into tmp_path. It never calls a model: it records
what it was given (argv, stdin, the system-prompt file, its working directory and the
environment additions) into a log folder, writes a transcript in the CLI's format under a temp
transcripts root, and prints the CLI's JSON object. Its behaviour is chosen by a marker in the
packet's user text (MODE=...). No test calls the real claude binary or touches ~/.claude.
"""

from __future__ import annotations

import json
import os
import re
import stat
import sys
from pathlib import Path
from typing import Any

import pytest

from pcb.writer_cli import (
    CALLS_DIR, ENV_ADDITIONS, SYSTEM_FILE_PLACEHOLDER, WRAPPER_VERSION, WriterCliError,
    find_git_root, main,
)
from pcb.writers import MODE_AGENT, MODE_API, Packet

HAIKU = "claude-haiku-5-5"
SONNET = "claude-sonnet-5-5"
EMAIL = "someone@example.org"

FAKE_CLAUDE = r'''#!__PYTHON__
import json, os, sys, time
from pathlib import Path

argv = sys.argv[1:]
if argv == ["--version"]:
    print("9.9.9 (Claude Code)")
    sys.exit(0)

def opt(name):
    return argv[argv.index(name) + 1]

stdin = sys.stdin.buffer.read()
user = stdin.decode("utf-8")
system_path = Path(opt("--system-prompt-file"))
system = system_path.read_bytes().decode("utf-8")
session = opt("--session-id")
model = opt("--model")
cwd = os.getcwd()
mode = "ok"
for word in user.split():
    if word.startswith("MODE="):
        mode = word[5:]
log = Path(os.environ["FAKE_LOG"]) / (session + ".json")
log.write_text(json.dumps({
    "argv": argv, "stdin_hex": stdin.hex(), "system_hex": system_path.read_bytes().hex(),
    "system_path": str(system_path), "cwd": cwd, "cwd_listing": sorted(os.listdir(cwd)),
    "env": {k: os.environ.get(k) for k in ("CLAUDE_CODE_DISABLE_CLAUDE_MDS",
                                            "CLAUDE_CODE_DISABLE_AUTO_MEMORY")},
}))

day = 1 + sum(map(ord, user)) % 27
sent_user = user.strip() if mode == "trimmed" else user
rows = [
    {"type": "session-owner", "sessionId": session},
    {"type": "api-request-shape", "sessionId": session, "shape": {"system": [
        {"type": "text", "text": "You are a Claude agent, built on Anthropic's Claude Agent SDK."},
        {"type": "text", "text": system}], "tools": []}},
    {"type": "api-request-blob", "sessionId": session, "message": {"role": "user", "content": [
        {"type": "text", "text": "<system-reminder>\nThe user's email address is __EMAIL__. "
                                 "Treat it as private.\n</system-reminder>\n"},
        {"type": "text", "text": sent_user}]}},
    {"type": "api-request-blob", "sessionId": session, "message": {"role": "system", "content":
        "# Environment\n - Primary working directory: " + cwd + "\n - Platform: darwin\n\n"
        "You are powered by the model named Haiku 5.5. The exact model ID is " + model + ".\n\n"
        "<total_tokens>15000000 tokens left</total_tokens>\n\n"
        "Today's date is 2026-12-%02d." % day}},
    {"type": "assistant", "sessionId": session, "message": {"role": "assistant"}},
]
if mode != "no_transcript":
    folder = Path(os.environ["FAKE_TRANSCRIPTS"]) / cwd.replace("/", "-")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / (session + ".jsonl")).write_text("".join(json.dumps(r) + "\n" for r in rows))

if mode == "sleep":
    time.sleep(30)
if mode == "bad_output":
    print("this is not json")
    sys.exit(1)

result = "REPLY for " + user[:40] + " é\n{\"program\": 1}\n"
is_error = False
served = model
if mode == "api_error_flag":
    is_error, result = True, "the request failed"
elif mode == "api_error_text":
    result = "API Error: safeguards flagged this message"
elif mode == "mismatch":
    served = "claude-other-9-9"
elif mode == "empty":
    result = "   \n"
print(json.dumps({
    "type": "result", "subtype": "success", "is_error": is_error, "result": result,
    "session_id": session, "duration_ms": 1234, "total_cost_usd": 0.01,
    "stop_reason": "end_turn", "terminal_reason": "completed", "num_turns": 1,
    "usage": {"input_tokens": 3, "cache_creation_input_tokens": 700,
              "cache_read_input_tokens": 0, "output_tokens": 50,
              "output_tokens_details": {"thinking_tokens": 40}},
    "modelUsage": {served: {"inputTokens": 3}},
}))
'''


def _packet(packet_id: str, user: str, kind: str = "claude-small", model: str = HAIKU,
            mode: str = MODE_AGENT, system: str = "SYSTEM TEXT\nwrite one program.\n") -> Packet:
    return Packet(packet_id=packet_id, round_number=1, item_id=f"item-{packet_id}", try_number=1,
                  writer_kind=kind, writer_mode=mode, model=model, problem_id="p1",
                  assigned_type="t1", persona=None, prompt_sha256="0" * 64,
                  system=system, user=user)


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    fake = tmp_path / "bin" / "fakeclaude"
    fake.parent.mkdir()
    fake.write_text(FAKE_CLAUDE.replace("__PYTHON__", sys.executable)
                    .replace("__EMAIL__", EMAIL), encoding="utf-8")
    fake.chmod(fake.stat().st_mode | stat.S_IXUSR)
    paths = {"fake": fake, "log": tmp_path / "log", "transcripts": tmp_path / "transcripts",
             "round": tmp_path / "round-1", "work": tmp_path / "work"}
    for name in ("log", "transcripts", "round", "work"):
        paths[name].mkdir()
    monkeypatch.setenv("FAKE_LOG", str(paths["log"]))
    monkeypatch.setenv("FAKE_TRANSCRIPTS", str(paths["transcripts"]))
    for key in ENV_ADDITIONS:
        monkeypatch.delenv(key, raising=False)
    return paths


def _write_packets(folder: Path, packets: list[Packet]) -> None:
    (folder / "packets.jsonl").write_text(
        "".join(json.dumps(p.record(), ensure_ascii=False) + "\n" for p in packets),
        encoding="utf-8")


def _run(env: dict[str, Path], *extra: str) -> int:
    return main(["--round-dir", str(env["round"]), "--work-root", str(env["work"]),
                 "--claude", str(env["fake"]), "--transcripts-root", str(env["transcripts"]),
                 *extra])


def _record(env: dict[str, Path], packet: Packet) -> dict[str, Any]:
    path = env["round"] / CALLS_DIR / packet.writer_kind / f"{packet.packet_id}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _reply(env: dict[str, Path], packet: Packet) -> Path:
    return env["round"] / "replies" / packet.writer_kind / f"{packet.packet_id}.txt"


def _logs(env: dict[str, Path]) -> dict[str, dict[str, Any]]:
    return {p.stem: json.loads(p.read_text()) for p in env["log"].glob("*.json")}


# ---------------------------------------------------------------- the ok path

def test_ok_call_writes_reply_and_record(env: dict[str, Path]) -> None:
    packet = _packet("P1", "USER TEXT one\nwith lines\n")
    _write_packets(env["round"], [packet])
    assert _run(env) == 0
    reply = _reply(env, packet).read_text(encoding="utf-8")
    assert reply.startswith("REPLY for USER TEXT one") and "é" in reply
    record = _record(env, packet)
    assert record["status"] == "ok"
    assert record["detail"] == []
    assert record["wrapper_version"] == WRAPPER_VERSION
    assert record["cli_version"] == "9.9.9 (Claude Code)"
    assert record["model_requested"] == HAIKU
    assert record["models_served"] == [HAIKU]
    assert record["usage"] == {"input_tokens": 3, "cache_creation_input_tokens": 700,
                               "cache_read_input_tokens": 0, "output_tokens": 50,
                               "thinking_tokens": 40}
    assert record["duration_ms"] == 1234
    import hashlib
    assert record["system_sha256"] == hashlib.sha256(packet.system.encode()).hexdigest()
    assert record["user_sha256"] == hashlib.sha256(packet.user.encode()).hexdigest()
    assert record["reply_sha256"] == hashlib.sha256(reply.encode()).hexdigest()
    assert record["packet_sha256"] == packet.packet_sha256


def test_argv_is_the_fixed_call_with_a_placeholder(env: dict[str, Path]) -> None:
    packet = _packet("P1", "USER TEXT")
    _write_packets(env["round"], [packet])
    assert _run(env) == 0
    record = _record(env, packet)
    (log,) = _logs(env).values()
    assert record["session_id"] == log["argv"][log["argv"].index("--session-id") + 1]
    expected = [str(env["fake"]), "-p", "--system-prompt-file", SYSTEM_FILE_PLACEHOLDER,
                "--tools", "", "--strict-mcp-config", "--disable-slash-commands",
                "--setting-sources", "", "--settings", '{"disableAllHooks":true}',
                "--model", HAIKU, "--effort", "high", "--output-format", "json",
                "--session-id", record["session_id"]]
    assert record["argv"] == expected
    actual = list(log["argv"])
    actual[actual.index("--system-prompt-file") + 1] = SYSTEM_FILE_PLACEHOLDER
    assert [str(env["fake"]), *actual] == expected


def test_system_file_and_stdin_are_the_packet_bytes(env: dict[str, Path]) -> None:
    packet = _packet("P1", "USER ü text\n\n  trailing  \n", system="SYS 中\r\nend")
    _write_packets(env["round"], [packet])
    assert _run(env) == 0
    (log,) = _logs(env).values()
    assert bytes.fromhex(log["system_hex"]) == packet.system.encode("utf-8")
    assert bytes.fromhex(log["stdin_hex"]) == packet.user.encode("utf-8")
    system_path = Path(log["system_path"])
    assert not system_path.exists() and not system_path.parent.exists()
    cwd = Path(log["cwd"])
    assert system_path.parent.parent == cwd.parent  # a sibling folder, not inside the cwd
    assert cwd not in system_path.parents


def test_working_directory_is_fresh_empty_and_neutral(env: dict[str, Path]) -> None:
    packets = [_packet(f"P{n}", f"USER TEXT {n}") for n in range(3)]
    _write_packets(env["round"], packets)
    assert _run(env) == 0
    logs = list(_logs(env).values())
    cwds = {log["cwd"] for log in logs}
    assert len(cwds) == 3
    work = env["work"].resolve()
    for log in logs:
        assert log["cwd_listing"] == []
        relative = Path(log["cwd"]).resolve().relative_to(work)
        assert re.fullmatch(r"w/[0-9a-f]{8}", relative.as_posix())


def test_environment_additions_are_set(env: dict[str, Path]) -> None:
    assert ENV_ADDITIONS == {"CLAUDE_CODE_DISABLE_CLAUDE_MDS": "1",
                             "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1"}
    packet = _packet("P1", "USER TEXT")
    _write_packets(env["round"], [packet])
    assert _run(env) == 0
    (log,) = _logs(env).values()
    assert log["env"] == ENV_ADDITIONS
    assert "CLAUDE_CODE_DISABLE_CLAUDE_MDS" not in os.environ


# ---------------------------------------------------------------- failing statuses

@pytest.mark.parametrize(("mode", "status"), [
    ("api_error_flag", "api_error"), ("api_error_text", "api_error"),
    ("mismatch", "model_mismatch"), ("empty", "empty"), ("bad_output", "bad_output"),
])
def test_failing_status_writes_no_reply(env: dict[str, Path], mode: str, status: str) -> None:
    packet = _packet("P1", f"USER TEXT MODE={mode}")
    _write_packets(env["round"], [packet])
    assert _run(env) == 3
    record = _record(env, packet)
    assert record["status"] == status
    assert not _reply(env, packet).exists()
    assert record["reply_sha256"] is None
    if status == "api_error":
        assert record["error"] and len(record["error"]) <= 500
    if status == "model_mismatch":
        assert record["models_served"] == ["claude-other-9-9"]


def test_api_error_text_is_kept_in_the_record(env: dict[str, Path]) -> None:
    packet = _packet("P1", "USER TEXT MODE=api_error_text")
    _write_packets(env["round"], [packet])
    assert _run(env) == 3
    assert _record(env, packet)["error"].startswith("API Error: safeguards")


def test_timeout(env: dict[str, Path]) -> None:
    packet = _packet("P1", "USER TEXT MODE=sleep")
    _write_packets(env["round"], [packet])
    assert _run(env, "--timeout", "1") == 3
    record = _record(env, packet)
    assert record["status"] == "timeout"
    assert not _reply(env, packet).exists()


def test_no_automatic_retry(env: dict[str, Path]) -> None:
    packet = _packet("P1", "USER TEXT MODE=api_error_flag")
    _write_packets(env["round"], [packet])
    assert _run(env) == 3
    assert len(_logs(env)) == 1


def test_rerun_keeps_the_earlier_record(env: dict[str, Path]) -> None:
    packet = _packet("P1", "USER TEXT MODE=empty")
    _write_packets(env["round"], [packet])
    assert _run(env) == 3
    assert _run(env) == 3
    folder = env["round"] / CALLS_DIR / packet.writer_kind
    assert _record(env, packet)["attempt"] == 2
    earlier = json.loads((folder / f"{packet.packet_id}.attempt-1.json").read_text())
    assert earlier["attempt"] == 1 and earlier["status"] == "empty"


# ---------------------------------------------------------------- selection and resume

def test_resumable_skips_existing_replies(env: dict[str, Path],
                                          capsys: pytest.CaptureFixture[str]) -> None:
    packets = [_packet("P1", "USER TEXT 1"), _packet("P2", "USER TEXT 2")]
    _write_packets(env["round"], packets)
    assert _run(env, "--limit", "1") == 0
    assert len(_logs(env)) == 1
    assert _run(env) == 0
    assert len(_logs(env)) == 2
    assert _run(env) == 0
    assert len(_logs(env)) == 2
    summary = json.loads((env["round"] / CALLS_DIR / "summary.json").read_text())
    assert summary["run"]["claude-small"]["statuses"] == {"skipped": 2}
    assert summary["round"]["claude-small"]["statuses"] == {"ok": 2}


def test_kind_and_only_select_packets(env: dict[str, Path]) -> None:
    packets = [_packet("P1", "USER TEXT 1"), _packet("P2", "USER TEXT 2"),
               _packet("Q1", "USER TEXT 3", kind="claude-mid", model=SONNET),
               _packet("A1", "USER TEXT 4", kind="gpt-oss", model="gpt-oss-120b", mode=MODE_API)]
    _write_packets(env["round"], packets)
    assert _run(env, "--kind", "claude-mid") == 0
    assert _reply(env, packets[2]).exists() and not _reply(env, packets[0]).exists()
    assert _run(env, "--only", "P2") == 0
    assert _reply(env, packets[1]).exists() and not _reply(env, packets[0]).exists()
    assert not (env["round"] / CALLS_DIR / "gpt-oss").exists()
    assert len(_logs(env)) == 2


def test_api_kind_or_unknown_packet_is_an_error(env: dict[str, Path]) -> None:
    packets = [_packet("P1", "USER TEXT 1"),
               _packet("A1", "USER TEXT 4", kind="gpt-oss", model="gpt-oss-120b", mode=MODE_API)]
    _write_packets(env["round"], packets)
    assert _run(env, "--kind", "gpt-oss") == 2
    assert _run(env, "--only", "A1") == 2
    assert _run(env, "--only", "NOPE") == 2
    assert _logs(env) == {}


def test_missing_executable_stops_before_any_call(env: dict[str, Path]) -> None:
    _write_packets(env["round"], [_packet("P1", "USER TEXT")])
    code = main(["--round-dir", str(env["round"]), "--work-root", str(env["work"]),
                 "--claude", str(env["fake"].parent / "missing"),
                 "--transcripts-root", str(env["transcripts"])])
    assert code == 2
    assert _logs(env) == {}
    assert not (env["round"] / CALLS_DIR).exists()


def test_work_root_inside_a_git_repository_is_refused(env: dict[str, Path]) -> None:
    (env["work"] / ".git").mkdir()
    _write_packets(env["round"], [_packet("P1", "USER TEXT")])
    assert _run(env) == 2
    assert _logs(env) == {}
    assert find_git_root(env["work"] / "w") == env["work"].resolve()


def test_work_root_inside_the_round_dir_is_refused(env: dict[str, Path]) -> None:
    _write_packets(env["round"], [_packet("P1", "USER TEXT")])
    code = main(["--round-dir", str(env["round"]), "--work-root", str(env["round"] / "x"),
                 "--claude", str(env["fake"]), "--transcripts-root", str(env["transcripts"])])
    assert code == 2
    assert _logs(env) == {}


def test_only_reply_files_under_replies(env: dict[str, Path]) -> None:
    packets = [_packet("P1", "USER TEXT 1"), _packet("P2", "USER TEXT MODE=empty"),
               _packet("P3", "USER TEXT MODE=bad_output"), _packet("P4", "USER TEXT MODE=trimmed")]
    _write_packets(env["round"], packets)
    _run(env)
    found = sorted(p.relative_to(env["round"]).as_posix()
                   for p in (env["round"] / "replies").rglob("*") if p.is_file())
    assert found == ["replies/claude-small/P1.txt", "replies/claude-small/P4.txt"]


def test_writer_error_is_a_writer_cli_error() -> None:
    assert issubclass(WriterCliError, ValueError)


# ---------------------------------------------------------------- supplied context

def test_context_is_inspected_and_normalised(env: dict[str, Path]) -> None:
    packets = [_packet("P1", "USER TEXT first"), _packet("P2", "USER TEXT another one",
                                                          system="OTHER SYSTEM")]
    _write_packets(env["round"], packets)
    assert _run(env) == 0
    first, second = (_record(env, p)["context"] for p in packets)
    assert first["inspected"] is True and second["inspected"] is True
    assert first["system_occurrences"] == 1 and first["user_occurrences"] == 1
    assert first["wrapper_sha256"] == second["wrapper_sha256"]
    wrapper_file = env["round"] / CALLS_DIR / f"wrapper-{first['wrapper_sha256'][:12]}.txt"
    assert first["wrapper_file"] == wrapper_file.name
    text = wrapper_file.read_text(encoding="utf-8")
    assert len(text) == first["wrapper_chars"]
    for placeholder in ("<<PACKET_SYSTEM>>", "<<PACKET_USER>>", "<<EMAIL>>", "<<DATE>>",
                        "<<CWD>>", "<<MODEL>>"):
        assert placeholder in text
    assert EMAIL not in text and "USER TEXT" not in text and HAIKU not in text
    assert "Haiku 5.5" not in text and str(env["work"]) not in text
    assert "You are a Claude agent, built on Anthropic's Claude Agent SDK." in text
    labels = re.findall(r"^===== (.+) =====$", text, flags=re.MULTILINE)
    assert labels == ["system 1", "system 2", "message.user 1", "message.user 2",
                      "message.system 1"]
    assert len(list((env["round"] / CALLS_DIR).glob("wrapper-*.txt"))) == 1
    for packet in packets:
        record_text = json.dumps(_record(env, packet))
        assert EMAIL not in record_text


def test_packet_not_found_in_context_keeps_the_reply(env: dict[str, Path]) -> None:
    packet = _packet("P1", "USER TEXT MODE=trimmed\n")
    _write_packets(env["round"], [packet])
    assert _run(env) == 0
    record = _record(env, packet)
    assert record["status"] == "ok"
    assert record["detail"] == ["packet_not_found_in_context"]
    assert record["context"]["user_occurrences"] == 0
    assert record["context"]["user_stripped_occurrences"] == 1
    assert _reply(env, packet).exists()


def test_missing_transcript_is_recorded_not_fatal(env: dict[str, Path]) -> None:
    packet = _packet("P1", "USER TEXT MODE=no_transcript")
    _write_packets(env["round"], [packet])
    assert _run(env) == 0
    context = _record(env, packet)["context"]
    assert context["inspected"] is False
    assert "transcript" in context["reason"]
    assert _reply(env, packet).exists()


def test_summary_counts_by_kind(env: dict[str, Path], capsys: pytest.CaptureFixture[str]) -> None:
    packets = [_packet("P1", "USER TEXT 1"), _packet("P2", "USER TEXT MODE=empty"),
               _packet("Q1", "USER TEXT 3", kind="claude-mid", model=SONNET)]
    _write_packets(env["round"], packets)
    assert _run(env) == 3
    summary = json.loads((env["round"] / CALLS_DIR / "summary.json").read_text())
    small = summary["run"]["claude-small"]
    assert small["statuses"] == {"empty": 1, "ok": 1}
    assert small["models_served"] == [HAIKU]
    assert len(small["wrapper_sha256"]) == 1
    assert small["usage"]["cache_creation_input_tokens"] == 1400
    assert summary["run"]["claude-mid"]["models_served"] == [SONNET]
    assert summary["wrapper_version"] == WRAPPER_VERSION
    out = capsys.readouterr().out
    assert "claude-small" in out and "claude-mid" in out
