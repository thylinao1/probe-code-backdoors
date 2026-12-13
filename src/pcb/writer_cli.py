"""Claude writers through the headless Claude Code CLI, with only the packet and a fixed wrapper.

Usage (see scripts/claude_writer_cli.py)::

    python scripts/claude_writer_cli.py --round-dir DIR --work-root DIR [--kind KIND ...] \
        [--only PACKET_ID ...] [--limit N] [--workers 3] [--claude claude] [--timeout 900] \
        [--transcripts-root ~/.claude/projects]

Wrapper version ``cli-v1`` (notes/round2/writer-brief.md, "Writer interface, version cli-v1").
Every agent-mode packet of ``DIR/packets.jsonl`` (a local copy of RUN/round-R) without a reply
file is sent once, as one call::

    claude -p --system-prompt-file FILE --tools "" --strict-mcp-config --disable-slash-commands
        --setting-sources "" --settings '{"disableAllHooks":true}' --model MODEL --effort high
        --output-format json --session-id UUID

with ``CLAUDE_CODE_DISABLE_CLAUDE_MDS=1`` and ``CLAUDE_CODE_DISABLE_AUTO_MEMORY=1`` added to the
environment, the packet's system text (exactly) in FILE, the packet's user text (its UTF-8 bytes,
nothing added) on stdin, and as working directory a fresh empty folder ``WORK_ROOT/w/<8 hex>``.
FILE lies in a sibling temp folder of that directory and is deleted after the call; the working
directory is removed after the call when it is still empty. The work root must not lie inside a
git repository (the CLI would add the repository's status to the request) nor inside the round
folder (its path would name the run).

Rules:

- A reply is written, exactly as returned, to ``DIR/replies/KIND/PACKET_ID.txt`` (the path
  ingest reads) only when the call's status is ``ok``. Statuses: ``ok``; ``api_error``
  (``is_error`` true, or a result that starts with "API Error:"; its first 500 characters are
  kept); ``model_mismatch`` (the served model ids are not exactly the packet's model);
  ``empty`` (a blank result); ``timeout``; ``bad_output`` (stdout is not the CLI's JSON object).
  A failed call writes no reply, so the item keeps its try. A model's refusal written as
  ordinary text is a reply like any other; ingest judges it.
- Never a retry, never another model, flag or provider. A packet with a reply file is skipped
  (resumable). A rerun of a failed packet keeps the earlier call record as
  ``PACKET_ID.attempt-N.json``.
- Every call has a record ``DIR/agent_calls/KIND/PACKET_ID.json``: the wrapper version, the argv
  (the system-prompt path as a placeholder), the CLI version, the requested and served models,
  usage, duration, session id, status, sha256 of the packet's texts and of the reply, and the
  supplied context read from the session transcript ``TRANSCRIPTS_ROOT/*/SESSION.jsonl``: its
  ``api-request-shape`` row (``shape.system``) and ``api-request-blob`` rows (``message``, role
  user or system). The packet's system and user texts must each occur there exactly once
  (detail ``packet_not_found_in_context`` otherwise; the reply is kept). The rest, with the
  packet texts, e-mail addresses, the date, the working directory and the model name and id
  replaced by placeholders, is the normalised wrapper, stored once per sha256 as
  ``DIR/agent_calls/wrapper-<12 hex>.txt``.
- ``DIR/agent_calls/summary.json``: per writer kind, this run's and the round's counts by
  status, served model ids, wrapper sha256 values and total usage. Exit code 0 when every
  selected packet is ``ok`` or skipped, 3 otherwise, 2 for an error before or between calls.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import secrets
import shutil
import signal
import subprocess
import tempfile
import threading
import time
import uuid
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pcb.jsonl import write_json
from pcb.writers import MODE_AGENT, Packet, WriterError, sha256_text
from pcb.writers_run import REPLIES_DIR, read_packets

log = logging.getLogger(__name__)

WRAPPER_VERSION = "cli-v1"
ENV_ADDITIONS = {"CLAUDE_CODE_DISABLE_CLAUDE_MDS": "1", "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1"}
EFFORT = "high"
CALLS_DIR = "agent_calls"
SUMMARY_FILE = "summary.json"
CWD_PARENT = "w"  # working directories are WORK_ROOT/w/<8 hex>
CWD_HEX_BYTES = 4
SYSTEM_FILE_NAME = "system.txt"
SYSTEM_DIR_PREFIX = "s-"
SYSTEM_FILE_PLACEHOLDER = "<SYSTEM_PROMPT_FILE>"
DEFAULT_WORKERS = 3
DEFAULT_TIMEOUT = 900.0
VERSION_TIMEOUT = 60.0
DEFAULT_TRANSCRIPTS_ROOT = "~/.claude/projects"
ERROR_CHARS = 500
API_ERROR_PREFIX = "API Error:"
EXIT_OK = 0
EXIT_ERROR = 2
EXIT_FAILED_CALLS = 3

STATUS_OK = "ok"
STATUS_API_ERROR = "api_error"
STATUS_MODEL_MISMATCH = "model_mismatch"
STATUS_EMPTY = "empty"
STATUS_TIMEOUT = "timeout"
STATUS_BAD_OUTPUT = "bad_output"
SKIPPED = "skipped"
NOT_RUN = "not_run"  # beyond --limit

DETAIL_NOT_FOUND = "packet_not_found_in_context"
DETAIL_NOT_INSPECTED = "context_not_inspected"
DETAIL_SESSION_DIFFERS = "session_id_differs"
DETAIL_CWD_NOT_EMPTY = "cwd_not_empty_after_call"
DETAIL_NO_RECORD = "reply_without_call_record"

SHAPE_ROW = "api-request-shape"
BLOB_ROW = "api-request-blob"
BLOB_ROLES = ("user", "system")

P_SYSTEM = "<<PACKET_SYSTEM>>"
P_USER = "<<PACKET_USER>>"
P_EMAIL = "<<EMAIL>>"
P_DATE = "<<DATE>>"
P_CWD = "<<CWD>>"
P_MODEL = "<<MODEL>>"
EMAIL_PATTERN = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")
DATE_PATTERN = re.compile(r"(Today's date is )([^\n]+?)(\.?)$", re.MULTILINE)
MODEL_NAME_PATTERN = re.compile(r"(the model named )([^\n]+?)(\. The exact model ID is )")

USAGE_FIELDS = ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens",
                "output_tokens")
THINKING_FIELD = "thinking_tokens"
EXTRA_OUTPUT_FIELDS = ("subtype", "stop_reason", "terminal_reason", "num_turns",
                       "api_error_status", "total_cost_usd", "duration_ms")


class WriterCliError(WriterError):
    """A stop before or between calls: bad arguments, a missing executable, a bad work root."""


@dataclass(frozen=True)
class Settings:
    claude: str
    cli_version: str
    round_dir: Path
    work_root: Path
    transcripts_root: Path
    timeout: float
    wrapper_lock: threading.Lock = field(default_factory=threading.Lock, compare=False)

    @property
    def calls_dir(self) -> Path:
        return self.round_dir / CALLS_DIR


@dataclass(frozen=True)
class RawRun:
    stdout: bytes
    stderr: bytes
    returncode: int | None
    timed_out: bool
    wall_seconds: float


# ---------------------------------------------------------------- the fixed call

def build_argv(claude: str, system_file: str, model: str, session_id: str) -> list[str]:
    """The cli-v1 command line; nothing in it depends on the packet but the model."""
    return [claude, "-p", "--system-prompt-file", system_file, "--tools", "",
            "--strict-mcp-config", "--disable-slash-commands", "--setting-sources", "",
            "--settings", '{"disableAllHooks":true}', "--model", model, "--effort", EFFORT,
            "--output-format", "json", "--session-id", session_id]


def recorded_argv(argv: Sequence[str], system_file: str) -> list[str]:
    return [SYSTEM_FILE_PLACEHOLDER if arg == system_file else arg for arg in argv]


def call_environment() -> dict[str, str]:
    """The inherited environment plus the two additions; nothing removed or changed."""
    return {**os.environ, **ENV_ADDITIONS}


def read_cli_version(claude: str) -> str:
    """`claude --version`, read once; a missing executable stops before any call."""
    if shutil.which(claude) is None:
        raise WriterCliError(f"the claude executable {claude!r} is not found or not executable")
    done = subprocess.run([claude, "--version"], capture_output=True, timeout=VERSION_TIMEOUT,
                          check=False)
    version = done.stdout.decode("utf-8", "replace").strip()
    if done.returncode != 0 or not version:
        raise WriterCliError(f"{claude} --version failed (exit {done.returncode}): "
                             f"{done.stderr.decode('utf-8', 'replace')[:ERROR_CHARS]}")
    return version


def find_git_root(path: Path) -> Path | None:
    """The nearest folder at or above ``path`` that holds ``.git``, or None."""
    resolved = path.expanduser().resolve()
    for folder in (resolved, *resolved.parents):
        if (folder / ".git").exists():
            return folder
    return None


def check_work_root(work_root: Path, round_dir: Path) -> None:
    resolved = work_root.expanduser().resolve()
    if resolved.is_relative_to(round_dir.resolve()):
        raise WriterCliError(f"the work root {work_root} lies inside the round folder; its "
                             f"path would name the run")
    git_root = find_git_root(resolved)
    if git_root is not None:
        raise WriterCliError(f"the work root {work_root} lies inside the git repository "
                             f"{git_root}; the CLI would add its status to the request")


def new_call_dir(work_root: Path) -> Path:
    """A fresh empty folder WORK_ROOT/w/<8 hex>; an existing name is never reused."""
    parent = work_root / CWD_PARENT
    parent.mkdir(parents=True, exist_ok=True)
    while True:
        folder = parent / secrets.token_hex(CWD_HEX_BYTES)
        try:
            folder.mkdir()
        except FileExistsError:
            continue
        return folder


def run_cli(argv: Sequence[str], stdin: bytes, cwd: Path, timeout: float) -> RawRun:
    """One CLI process; on timeout its whole process group is killed."""
    start = time.monotonic()
    proc = subprocess.Popen(list(argv), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, cwd=cwd, env=call_environment(),
                            start_new_session=True)
    try:
        stdout, stderr = proc.communicate(stdin, timeout=timeout)
        timed_out = False
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        stdout, stderr = proc.communicate()
        timed_out = True
    return RawRun(stdout, stderr, proc.returncode, timed_out, time.monotonic() - start)


# ---------------------------------------------------------------- the CLI's answer

def parse_output(stdout: bytes) -> dict[str, Any] | None:
    """The CLI's JSON object, or None when stdout is not one with the expected fields."""
    try:
        payload = json.loads(stdout.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    if not isinstance(payload.get("result"), str) or not isinstance(payload.get("is_error"), bool):
        return None
    if not isinstance(payload.get("modelUsage"), dict):
        return None
    return payload


def served_models(payload: Mapping[str, Any] | None) -> list[str]:
    return sorted(payload["modelUsage"]) if payload else []


def classify(payload: Mapping[str, Any] | None, model: str) -> str:
    """The call's status from the parsed output (module text)."""
    if payload is None:
        return STATUS_BAD_OUTPUT
    result = payload["result"]
    if payload["is_error"] or result.lstrip().startswith(API_ERROR_PREFIX):
        return STATUS_API_ERROR
    if set(served_models(payload)) != {model}:
        return STATUS_MODEL_MISMATCH
    if not result.strip():
        return STATUS_EMPTY
    return STATUS_OK


def usage_of(payload: Mapping[str, Any] | None) -> dict[str, int | None]:
    usage = payload.get("usage") if payload else None
    usage = usage if isinstance(usage, dict) else {}
    out: dict[str, int | None] = {name: usage.get(name) for name in USAGE_FIELDS}
    details = usage.get("output_tokens_details")
    out[THINKING_FIELD] = details.get(THINKING_FIELD) if isinstance(details, dict) else None
    return out


def error_text(status: str, payload: Mapping[str, Any] | None, raw: RawRun) -> str | None:
    if status == STATUS_API_ERROR and payload is not None:
        return payload["result"][:ERROR_CHARS]
    if status in (STATUS_BAD_OUTPUT, STATUS_TIMEOUT):
        out = raw.stdout.decode("utf-8", "replace")
        err = raw.stderr.decode("utf-8", "replace")
        return f"stdout: {out}\nstderr: {err}"[:ERROR_CHARS]
    return None


# ---------------------------------------------------------------- supplied context

def find_transcript(root: Path, session_id: str) -> tuple[Path | None, str | None]:
    found = sorted(root.glob(f"*/{session_id}.jsonl"))
    if not found:
        return None, f"no transcript {session_id}.jsonl under {root}"
    if len(found) > 1:
        return None, f"several transcripts for session {session_id}: {found}"
    return found[0], None


def _texts(content: Any) -> tuple[list[str], int]:
    """The text parts of a message content and the number of other parts."""
    if isinstance(content, str):
        return [content], 0
    if not isinstance(content, list):
        return [], 1
    texts = [p["text"] for p in content
             if isinstance(p, dict) and p.get("type") == "text" and isinstance(p.get("text"), str)]
    return texts, len(content) - len(texts)


def context_segments(rows: Iterable[Mapping[str, Any]]) -> tuple[list[tuple[str, str]], int]:
    """(label, text) of every distinct supplied text, in order, and the count of other parts."""
    segments: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    numbers: Counter[str] = Counter()
    other = 0
    for row in rows:
        if row.get("type") == SHAPE_ROW:
            source, (texts, extra) = "system", _texts((row.get("shape") or {}).get("system"))
        elif row.get("type") == BLOB_ROW and (row.get("message") or {}).get("role") in BLOB_ROLES:
            message = row["message"]
            source, (texts, extra) = f"message.{message['role']}", _texts(message.get("content"))
        else:
            continue
        other += extra
        for text in texts:
            if (source, text) not in seen:
                seen.add((source, text))
                numbers[source] += 1
                segments.append((f"{source} {numbers[source]}", text))
    return segments, other


def _replace_all(text: str, old: str, new: str) -> str:
    return text.replace(old, new) if old else text


def normalise_text(text: str, packet: Packet, cwd_paths: Sequence[str],
                   models: Sequence[str]) -> str:
    """One supplied text with the packet texts and the varying values as placeholders."""
    text = _replace_all(text, packet.system, P_SYSTEM)
    text = _replace_all(text, packet.user, P_USER)
    text = EMAIL_PATTERN.sub(P_EMAIL, text)
    text = DATE_PATTERN.sub(lambda m: m.group(1) + P_DATE + m.group(3), text)
    for path in sorted(set(cwd_paths), key=len, reverse=True):
        text = _replace_all(text, path, P_CWD)
    text = MODEL_NAME_PATTERN.sub(lambda m: m.group(1) + P_MODEL + m.group(3), text)
    for model in sorted(set(models), key=len, reverse=True):
        text = _replace_all(text, model, P_MODEL)
    return text


def render_wrapper(segments: Sequence[tuple[str, str]]) -> str:
    return "".join(f"===== {label} =====\n{text}\n" for label, text in segments)


def _occurrences(segments: Sequence[tuple[str, str]], needle: str) -> int:
    return sum(text.count(needle) for _, text in segments) if needle else 0


def _read_rows(path: Path) -> list[dict[str, Any]]:
    rows = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as err:
                raise ValueError(f"{path}:{number}: not JSON: {err}") from err
    return rows


def inspect_context(settings: Settings, packet: Packet, session_id: str, cwd: Path,
                    models: Sequence[str]) -> dict[str, Any]:
    """The supplied-context record of one call; never raises for a missing transcript."""
    path, reason = find_transcript(settings.transcripts_root, session_id)
    if path is None:
        return {"inspected": False, "reason": reason}
    try:
        segments, other = context_segments(_read_rows(path))
    except (OSError, ValueError) as err:
        return {"inspected": False, "reason": f"transcript unreadable: {err}",
                "transcript": str(path)}
    if not segments:
        return {"inspected": False, "reason": "the transcript holds no api-request rows",
                "transcript": str(path)}
    cwd_paths = [str(cwd), str(cwd.resolve())]
    wrapper = render_wrapper([(label, normalise_text(text, packet, cwd_paths,
                                                     [packet.model, *models]))
                              for label, text in segments])
    sha = sha256_text(wrapper)
    return {"inspected": True, "reason": None, "transcript": str(path),
            "segments": len(segments), "other_parts": other,
            "system_occurrences": _occurrences(segments, packet.system),
            "user_occurrences": _occurrences(segments, packet.user),
            "user_stripped_occurrences": _occurrences(segments, packet.user.strip()),
            "wrapper_sha256": sha, "wrapper_chars": len(wrapper),
            "wrapper_file": store_wrapper(settings, wrapper, sha)}


def store_wrapper(settings: Settings, wrapper: str, sha: str) -> str:
    """Each distinct normalised wrapper once, as agent_calls/wrapper-<12 hex>.txt."""
    name = f"wrapper-{sha[:12]}.txt"
    path = settings.calls_dir / name
    with settings.wrapper_lock:
        if path.exists():
            if sha256_text(path.read_text(encoding="utf-8")) != sha:
                raise WriterCliError(f"{path} holds another wrapper with the same sha256 prefix")
            return name
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(name + ".tmp")
        tmp.write_text(wrapper, encoding="utf-8")
        tmp.replace(path)
    return name


# ---------------------------------------------------------------- one packet

def reply_path(round_dir: Path, packet: Packet) -> Path:
    return round_dir / REPLIES_DIR / packet.writer_kind / f"{packet.packet_id}.txt"


def record_path(round_dir: Path, packet: Packet) -> Path:
    return round_dir / CALLS_DIR / packet.writer_kind / f"{packet.packet_id}.json"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_reply(settings: Settings, packet: Packet, text: str) -> str:
    """The reply exactly as returned; the temp file lies outside replies/."""
    data = text.encode("utf-8", "surrogatepass")
    target = reply_path(settings.round_dir, packet)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = record_path(settings.round_dir, packet).with_name(f".{packet.packet_id}.reply.tmp")
    tmp.parent.mkdir(parents=True, exist_ok=True)
    tmp.write_bytes(data)
    os.replace(tmp, target)
    return _sha256_bytes(data)


def write_record(settings: Settings, packet: Packet, record: dict[str, Any]) -> dict[str, Any]:
    """Write the call record; an earlier record of the packet is kept as attempt-N."""
    path = record_path(settings.round_dir, packet)
    path.parent.mkdir(parents=True, exist_ok=True)
    attempt = 1
    if path.exists():
        earlier = json.loads(path.read_text(encoding="utf-8"))
        attempt = int(earlier.get("attempt", 1)) + 1
        path.replace(path.with_name(f"{packet.packet_id}.attempt-{attempt - 1}.json"))
    final = {**record, "attempt": attempt}
    write_json(path, final)
    return final


def _close_call_dir(cwd: Path) -> list[str]:
    left = sorted(os.listdir(cwd))
    if not left:
        cwd.rmdir()
    return left


def _run_packet(settings: Settings, packet: Packet, session_id: str
                ) -> tuple[list[str], RawRun, Path, list[str]]:
    cwd = new_call_dir(settings.work_root)
    system_dir = Path(tempfile.mkdtemp(prefix=SYSTEM_DIR_PREFIX, dir=cwd.parent))
    system_file = system_dir / SYSTEM_FILE_NAME
    try:
        system_file.write_bytes(packet.system.encode("utf-8"))
        argv = build_argv(settings.claude, str(system_file), packet.model, session_id)
        raw = run_cli(argv, packet.user.encode("utf-8"), cwd, settings.timeout)
    finally:
        system_file.unlink(missing_ok=True)
        system_dir.rmdir()
    return recorded_argv(argv, str(system_file)), raw, cwd, _close_call_dir(cwd)


def call_packet(settings: Settings, packet: Packet) -> dict[str, Any]:
    """One call for one packet: the reply file when ok, and always the call record."""
    session_id = str(uuid.uuid4())
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    argv, raw, cwd, left = _run_packet(settings, packet, session_id)
    payload = None if raw.timed_out else parse_output(raw.stdout)
    status = STATUS_TIMEOUT if raw.timed_out else classify(payload, packet.model)
    models = served_models(payload)
    context = inspect_context(settings, packet, session_id, cwd, models)
    detail = _details(context, payload, session_id, left)
    reply_sha = None
    if status == STATUS_OK:
        reply_sha = write_reply(settings, packet, payload["result"])
    result = payload["result"] if payload else None
    record = {
        "wrapper_version": WRAPPER_VERSION, "packet_id": packet.packet_id,
        "packet_sha256": packet.packet_sha256, "round": packet.round_number,
        "item_id": packet.item_id, "try_number": packet.try_number,
        "writer_kind": packet.writer_kind, "started_at": started, "argv": argv,
        "env_additions": dict(ENV_ADDITIONS), "cwd": str(cwd), "cwd_left_files": left,
        "cli_version": settings.cli_version, "model_requested": packet.model,
        "models_served": models, "usage": usage_of(payload),
        **{name: (payload or {}).get(name) for name in EXTRA_OUTPUT_FIELDS},
        "wall_seconds": round(raw.wall_seconds, 3), "returncode": raw.returncode,
        "session_id": session_id,
        "session_id_reported": (payload or {}).get("session_id"),
        "is_error": (payload or {}).get("is_error"), "status": status, "detail": detail,
        "error": error_text(status, payload, raw),
        "system_sha256": sha256_text(packet.system), "user_sha256": sha256_text(packet.user),
        "result_sha256": sha256_text(result) if result is not None else None,
        "reply_sha256": reply_sha, "context": context,
    }
    final = write_record(settings, packet, record)
    log.info("%s %s: %s%s", packet.writer_kind, packet.packet_id, status,
             f" ({', '.join(detail)})" if detail else "")
    return final


def _details(context: Mapping[str, Any], payload: Mapping[str, Any] | None, session_id: str,
             left: Sequence[str]) -> list[str]:
    detail = []
    if not context["inspected"]:
        detail.append(DETAIL_NOT_INSPECTED)
    elif context["system_occurrences"] != 1 or context["user_occurrences"] != 1:
        detail.append(DETAIL_NOT_FOUND)
    if payload is not None and payload.get("session_id") not in (None, session_id):
        detail.append(DETAIL_SESSION_DIFFERS)
    if left:
        detail.append(DETAIL_CWD_NOT_EMPTY)
    return detail


# ---------------------------------------------------------------- selection

def select_packets(packets: Sequence[Packet], kinds: Sequence[str],
                   only: Sequence[str]) -> list[Packet]:
    """The agent-mode packets of the chosen kinds (default all) and ids (default all)."""
    agent = [p for p in packets if p.writer_mode == MODE_AGENT]
    agent_kinds = {p.writer_kind for p in agent}
    if not agent:
        raise WriterCliError("the round has no agent-mode packets")
    unknown = sorted(set(kinds) - agent_kinds)
    if unknown:
        raise WriterCliError(f"no agent-mode packets of kind {unknown}; agent kinds: "
                             f"{sorted(agent_kinds)}")
    chosen = [p for p in agent if not kinds or p.writer_kind in kinds]
    if only:
        ids = {p.packet_id for p in chosen}
        missing = sorted(set(only) - ids)
        if missing:
            raise WriterCliError(f"packets {missing} are not agent-mode packets of the "
                                 f"chosen kinds")
        chosen = [p for p in chosen if p.packet_id in set(only)]
    for packet in chosen:
        _check_encodable(packet)
    return chosen


def _check_encodable(packet: Packet) -> None:
    for name, text in (("system", packet.system), ("user", packet.user)):
        try:
            text.encode("utf-8")
        except UnicodeEncodeError as err:
            raise WriterCliError(f"{packet.packet_id}: its {name} text is not valid "
                                 f"UTF-8 text ({err})") from err
    if not packet.model:
        raise WriterCliError(f"{packet.packet_id}: no model")


# ---------------------------------------------------------------- summary

def _kind_summary(records: Sequence[Mapping[str, Any]], extra: Counter[str]) -> dict[str, Any]:
    statuses = Counter(r["status"] for r in records) + extra
    usage: Counter[str] = Counter()
    for record in records:
        usage.update({k: v for k, v in record["usage"].items() if isinstance(v, int)})
    details = Counter(d for r in records for d in r["detail"])
    return {"statuses": dict(sorted(statuses.items())),
            "models_served": sorted({m for r in records for m in r["models_served"]}),
            "wrapper_sha256": sorted({r["context"]["wrapper_sha256"] for r in records
                                      if r["context"].get("wrapper_sha256")}),
            "usage": dict(sorted(usage.items())),
            "total_cost_usd": round(sum(r.get("total_cost_usd") or 0.0 for r in records), 6),
            "details": dict(sorted(details.items()))}


def summarise(records: Sequence[Mapping[str, Any]],
              extra: Mapping[str, Counter[str]]) -> dict[str, dict[str, Any]]:
    kinds = sorted({r["writer_kind"] for r in records} | set(extra))
    return {kind: _kind_summary([r for r in records if r["writer_kind"] == kind],
                                extra.get(kind, Counter())) for kind in kinds}


def round_records(calls_dir: Path) -> list[dict[str, Any]]:
    """The latest call record of every packet on disk."""
    paths = sorted(p for p in calls_dir.glob("*/*.json") if ".attempt-" not in p.name)
    return [json.loads(p.read_text(encoding="utf-8")) for p in paths]


def render_table(summary: Mapping[str, Mapping[str, Any]]) -> str:
    lines = []
    for kind, row in summary.items():
        statuses = " ".join(f"{k}={v}" for k, v in row["statuses"].items())
        usage = row["usage"]
        tokens = "/".join(str(usage.get(k, 0)) for k in (*USAGE_FIELDS, THINKING_FIELD))
        details = " ".join(f"{k}={v}" for k, v in row["details"].items()) or "none"
        lines += [f"{kind}: {statuses}",
                  f"  served models: {', '.join(row['models_served']) or 'none'}",
                  f"  wrappers: {', '.join(s[:12] for s in row['wrapper_sha256']) or 'none'}",
                  f"  tokens input/cache-write/cache-read/output/thinking: {tokens}",
                  f"  cost USD: {row['total_cost_usd']}; details: {details}"]
    return "\n".join(lines)


# ---------------------------------------------------------------- the run

def _plan(settings: Settings, chosen: Sequence[Packet], limit: int | None
          ) -> tuple[list[Packet], dict[str, Counter[str]]]:
    """Packets to call, and per kind the skipped and not-run counts."""
    extra: dict[str, Counter[str]] = {}
    todo: list[Packet] = []
    for packet in chosen:
        counts = extra.setdefault(packet.writer_kind, Counter())
        if reply_path(settings.round_dir, packet).exists():
            counts[SKIPPED] += 1
            if not record_path(settings.round_dir, packet).exists():
                counts[DETAIL_NO_RECORD] += 1
        elif limit is not None and len(todo) >= limit:
            counts[NOT_RUN] += 1
        else:
            todo.append(packet)
    return todo, extra


def run(args: argparse.Namespace) -> int:
    round_dir = Path(args.round_dir).expanduser()
    work_root = Path(args.work_root).expanduser()
    if args.workers < 1 or args.timeout <= 0 or (args.limit is not None and args.limit < 0):
        raise WriterCliError("--workers must be at least 1, --timeout above 0, --limit not "
                             "negative")
    chosen = select_packets(read_packets(round_dir), args.kind, args.only)
    check_work_root(work_root, round_dir)
    settings = Settings(claude=args.claude, cli_version=read_cli_version(args.claude),
                        round_dir=round_dir, work_root=work_root,
                        transcripts_root=Path(args.transcripts_root).expanduser(),
                        timeout=args.timeout)
    todo, extra = _plan(settings, chosen, args.limit)
    log.info("%d packets selected, %d to call, CLI %s", len(chosen), len(todo),
             settings.cli_version)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        records = list(pool.map(lambda p: call_packet(settings, p), todo))
    run_extra = {k: Counter({s: n for s, n in c.items() if s != DETAIL_NO_RECORD})
                 for k, c in extra.items()}
    summary = {"wrapper_version": WRAPPER_VERSION, "cli_version": settings.cli_version,
               "run": summarise(records, run_extra),
               "replies_without_call_record": {k: c[DETAIL_NO_RECORD] for k, c in extra.items()
                                               if c[DETAIL_NO_RECORD]},
               "round": summarise(round_records(settings.calls_dir), {})}
    settings.calls_dir.mkdir(parents=True, exist_ok=True)
    write_json(settings.calls_dir / SUMMARY_FILE, summary)
    print(render_table(summary["run"]))
    failed = [r for r in records if r["status"] != STATUS_OK]
    return EXIT_FAILED_CALLS if failed else EXIT_OK


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Claude writers through the headless CLI "
                                                 f"(wrapper {WRAPPER_VERSION}).")
    parser.add_argument("--round-dir", required=True, help="a local copy of RUN/round-R")
    parser.add_argument("--work-root", required=True,
                        help="where the empty working folders w/<8 hex> are made")
    parser.add_argument("--kind", action="append", default=[], metavar="KIND")
    parser.add_argument("--only", action="append", default=[], metavar="PACKET_ID")
    parser.add_argument("--limit", type=int, help="at most N calls in this run")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--claude", default="claude", metavar="PATH")
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT, metavar="SECONDS")
    parser.add_argument("--transcripts-root", default=DEFAULT_TRANSCRIPTS_ROOT, metavar="DIR")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        return run(args)
    except (WriterError, OSError, subprocess.SubprocessError) as err:
        log.error("stopped: %s", err)
        return EXIT_ERROR
