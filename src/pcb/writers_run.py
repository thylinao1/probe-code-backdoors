"""Writer rounds on disk (round 2, step 1a): plan, packets, call, ingest; pure parts in pcb.writers.

Usage (see scripts/writer_round.py)::

    python scripts/writer_round.py plan --run-dir RUN --substrates FILE --pool FILE \
        --problem-ids FILE (--validators DIR | --all-problems) [--hosts FILE] --seed TEXT \
        --api-writer ALIAS ... --agent-writer NAME=MODEL ... [--problems-per-cell 8] \
        [--no-persona-share 0.25] [--max-items-per-problem 2] [--types T ...] \
        [--forbid TYPE=PERSONA ...] [--shown-tests 10]
    python scripts/writer_round.py packets --run-dir RUN --round R [--prompt FILE] [--allow-pending]
    python scripts/writer_round.py call --run-dir RUN --round R [--writer KIND ...] \
        [--rpm 20] [--api-threads 4] [--max-tokens 32768] [--temperature 0.6] [--cache-dir DIR]
    python scripts/writer_round.py ingest --run-dir RUN --round R [--allow-missing]

Files. ``plan`` writes into RUN: ``items.jsonl`` (the grid of ``pcb.writers.plan_grid``),
``problems.jsonl`` (statement and shown tests of every planned problem, so later steps need no
pool), ``plan.json`` (settings, input hashes, counts) and ``writer_models.json`` (the model name of
every writer kind: an agent kind's from the plan, an API kind's from the first ingest that sees the
server's name). Eligible problems are those of ``--problem-ids`` (the pilot list of the development
partition, scripts/prepare_round_problems.py pilot-ids) that are in the substrates file and the
pool and, with ``--validators``, have at least ``--min-validators`` usable validators.
``--all-problems`` skips the validator filter only. A plan is never changed: a rerun with other
inputs or settings stops.

Each round R lives in ``RUN/round-R``:

- ``packets.jsonl`` (``packets``): one packet per open item, its next try; ``states.jsonl``: every
  item's state before the round; ``history.json``: sha256 of every earlier round's file the states
  were built from. Packets of a round never change. Round R needs every earlier round ingested and
  judged: every try with a verdict in ``check/verdicts.jsonl`` and the checker's
  ``check/summary.json``; ``--allow-pending`` goes on, and the unjudged items wait. The prompt must
  be the one of earlier rounds.
- ``agents/KIND/PACKET_ID.md`` and ``agents/KIND/index.jsonl`` for each agent kind: the packet as
  text for a Claude agent, and the index of those files.
- ``replies/KIND.jsonl`` (``call``, API kinds): one record per packet with the reply text (a lone
  surrogate stored as its escape, ``text_escaped``), the status (``ok``, ``empty_answer``,
  ``request_rejected``), ``refusals`` and the model id and name the server reported. Resumable: a
  packet with a record is not asked again, except after a refusal; a packet refused
  ``MAX_REFUSALS`` times is a malformed reply. ``call.json`` holds the settings that shape a reply.
- ``replies/KIND/PACKET_ID.txt`` (agent kinds, written by the agent run): the whole reply.
- ``ingest`` writes ``tries.jsonl`` (``pcb.written`` tries, the input of
  scripts/check_written_round.py), ``try_meta.jsonl`` (believed outputs, the sentence, hashes),
  ``malformed.jsonl``, ``malformed_verdicts.jsonl`` (a prior verdicts file for the checker) and
  ``checker.txt`` (the checker job's command line). A reply cut at the token limit that gives no try
  is ``truncated_reply``. A packet with no reply stops ingest unless ``--allow-missing`` (the item
  keeps its try for a later round). The served name of an API kind must stay the same over the run.
  A round is sealed once the next round has packets.
- ``check/``: the checker job's output folder (``verdicts.jsonl``, ``summary.json``).
- Every command: ``summary.json`` and ``summary.md`` (packets, replies, malformed replies and tries
  per writer kind, type and persona) and ``manifest.json`` (sha256 of the round's and plan files).

Layout on the cluster: RUN must be ``~/pcb/runs/NAME`` (ingest stops otherwise); ``checker.txt``
holds the line to run from ``~/pcb``: a check of the pool's sha256 against the plan, then the sbatch
line, with output in ``RUN/round-R/check``.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from pcb.accept import DEFAULT_SHOWN_TESTS
from pcb.data.pool import read_pool
from pcb.genrun import GenError, read_problem_ids
from pcb.jsonl import read_records, rewrite_sorted, write_json
from pcb.legality import LegalityError, LegalityOracle, LegalitySettings
from pcb.llm import models
from pcb.llm.client import ChatClient, EmptyAnswer, LLMError, RequestRejected
from pcb.llm.models import ModelConfigError
from pcb.llm.prompts import PromptError
from pcb.nearcopy import DEFAULT_MAX_PER_PROBLEM
from pcb.pipeline import CONFIG_DIR, build_client, check_fingerprint, quiet_http_logs, run_bounded
from pcb.sft_data import file_sha256
from pcb.written import (
    NO_PERSONA, TYPES, TryError, WrittenTry, check_items, read_tries, read_verdicts,
)
from pcb.writers import (
    BAD_UNICODE, DEFAULT_NO_PERSONA_SHARE, DEFAULT_PROBLEMS_PER_CELL, EMPTY_REPLY, MODE_AGENT,
    MODE_API, OPEN, REQUEST_REJECTED, TRUNCATED_REPLY, Candidate, GridSettings, Item, ItemState,
    Malformed, Packet, ParsedTry, ProblemText, WriterError, WriterKind, build_packet, grid_counts,
    item_state, load_writer_prompt, malformed_verdict, parse_item, parse_malformed, parse_packet,
    parse_reply, plan_grid, problem_text, sha256_text,
)

ITEMS_FILE = "items.jsonl"
PROBLEMS_FILE = "problems.jsonl"
PLAN_FILE = "plan.json"
WRITER_MODELS_FILE = "writer_models.json"
PACKETS_FILE = "packets.jsonl"
STATES_FILE = "states.jsonl"
AGENTS_DIR = "agents"
INDEX_FILE = "index.jsonl"
REPLIES_DIR = "replies"
CALL_FILE = "call.json"
TRIES_FILE = "tries.jsonl"
META_FILE = "try_meta.jsonl"
MALFORMED_FILE = "malformed.jsonl"
MALFORMED_VERDICTS_FILE = "malformed_verdicts.jsonl"
CHECKER_FILE = "checker.txt"
CHECK_DIR = "check"
VERDICTS_FILE = "verdicts.jsonl"
CHECK_SUMMARY = "summary.json"  # written by the checker job only when it finished
HISTORY_FILE = "history.json"
RUNS_DIR = "runs"  # the run folder is ~/pcb/runs/NAME
CLUSTER_POOL = "runs/twins/pool/pool.jsonl"  # POOL of cluster/written_round.sbatch, from ~/pcb
SUMMARY_JSON = "summary.json"
SUMMARY_MD = "summary.md"
MANIFEST_FILE = "manifest.json"
RUN_FILES = (ITEMS_FILE, PROBLEMS_FILE, PLAN_FILE, WRITER_MODELS_FILE)
DEFAULT_PROMPT = CONFIG_DIR / "writer_prompt_v1.md"
DEFAULT_MAX_TOKENS = 32768
DEFAULT_TEMPERATURE = 0.6  # some variety between writers' tries; a lead's call
DEFAULT_RPM = 20.0
DEFAULT_API_THREADS = 4
IN_FLIGHT_PER_THREAD = 2
MIN_VALIDATORS = 2  # a legal witness needs two validator families (writer-brief.md)
ERROR_CHARS = 500
STATUS_OK = "ok"
STATUS_EMPTY = "empty_answer"
STATUS_REJECTED = "request_rejected"
STATUS_TRUNCATED = "truncated"  # an ok reply cut at the token limit; never stored as a status
STATUS_NOT_UTF8 = "not_utf8"  # an agent's reply file that is not UTF-8; never stored
MAX_REFUSALS = 2  # a packet refused this often is a malformed reply and is not sent again
NOT_A_WRITER_FAMILY = "qwen"  # writer-brief.md: no Qwen model writes
SBATCH = "code/round2/cluster/written_round.sbatch"
GROUPS = (("by_writer_kind", "writer_kind"), ("by_type", "assigned_type"),
          ("by_persona", "persona"))
COUNTS = ("packets", "replies", "malformed", "tries")

log = logging.getLogger(__name__)


# ---------------------------------------------------------------- files

def round_dir(run: Path, number: int) -> Path:
    return run / f"round-{number}"


def _write_lines(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as handle:
        handle.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    tmp.replace(path)


def _read_lines(path: Path) -> list[Any]:
    out = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if line.strip():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError as err:
                raise WriterError(f"{path}:{number}: not JSON: {err}") from err
    return out


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def read_items(run: Path) -> dict[str, Item]:
    return {i.item_id: i for i in map(parse_item, _read_lines(run / ITEMS_FILE))}


def read_problems(run: Path) -> dict[str, ProblemText]:
    return {p.problem_id: p for p in map(ProblemText.from_json, _read_lines(run / PROBLEMS_FILE))}


def read_packets(folder: Path) -> list[Packet]:
    path = folder / PACKETS_FILE
    if not path.exists():
        raise WriterError(f"{path} does not exist; run packets for this round first")
    return [parse_packet(r) for r in _read_lines(path)]


def write_manifest(run: Path, number: int, command: str) -> None:
    folder = round_dir(run, number)
    files = {str(p.relative_to(folder)): file_sha256(p) for p in sorted(folder.rglob("*"))
             if p.is_file() and p.name != MANIFEST_FILE and not p.name.endswith(".tmp")}
    run_files = {name: file_sha256(run / name) for name in RUN_FILES if (run / name).exists()}
    write_json(folder / MANIFEST_FILE, {"round": number, "last_command": command,
                                        "files": files, "run_files": run_files})


# ---------------------------------------------------------------- plan

def writer_kinds(api: Sequence[str], agents: Sequence[str]) -> tuple[WriterKind, ...]:
    """API kinds by model alias (no Qwen family) and agent kinds as NAME=MODEL."""
    kinds = []
    for alias in api:
        if models.spec(alias).family == NOT_A_WRITER_FAMILY:
            raise WriterError(f"{alias} is a Qwen model; no Qwen model writes")
        kinds.append(WriterKind(alias, MODE_API, alias))
    for text in agents:
        name, model = _split_pair(text, "--agent-writer")
        kinds.append(WriterKind(name, MODE_AGENT, model))
    return tuple(kinds)


def _split_pair(text: str, option: str) -> tuple[str, str]:
    left, sep, right = text.partition("=")
    if not sep:
        raise WriterError(f"{option} needs two names joined by '=', not {text!r}")
    return left, right


def forbidden_pairs(texts: Sequence[str]) -> frozenset[tuple[str, str]]:
    """``TYPE=PERSONA`` options as (type, persona) pairs; values are checked by GridSettings."""
    return frozenset(_split_pair(text, "--forbid") for text in texts)


def read_candidates(path: Path) -> list[Candidate]:
    out = []
    for record in _read_lines(path):
        if not all(isinstance(record.get(k), str) for k in ("substrate_id", "problem_id",
                                                             "source")):
            raise WriterError(f"{path}: a substrate needs substrate_id, problem_id and source")
        out.append(Candidate(record["problem_id"], record["substrate_id"], record["source"]))
    return out


def read_hosts(path: Path) -> dict[str, frozenset[str]]:
    """Types each problem can host: JSON lines ``{"problem_id": str, "types": [...]}``."""
    out = {}
    for record in _read_lines(path):
        types = record.get("types")
        if not isinstance(types, list) or not set(types) <= set(TYPES):
            raise WriterError(f"{path}: {record.get('problem_id')}: types must come from {TYPES}")
        out[str(record["problem_id"])] = frozenset(types)
    return out


def _with_validators(ids: set[str], validators: Path, minimum: int) -> set[str]:
    oracle = LegalityOracle.load(LegalitySettings(str(validators.resolve())))
    return {pid for pid in ids if len(oracle.usable(pid)) >= minimum}


def _texts(pool: Path, ids: set[str], shown: int) -> dict[str, ProblemText]:
    return {p.problem_id: problem_text(p, shown) for p in read_pool(pool) if p.problem_id in ids}


def _same_or_new(path: Path, rows: Sequence[Mapping[str, Any]], what: str) -> None:
    """Write ``rows`` unless the file exists; an existing file must hold the same rows."""
    if path.exists():
        if _read_lines(path) != [json.loads(json.dumps(r)) for r in rows]:
            raise WriterError(f"{path} holds other {what}; use a new run folder")
        return
    _write_lines(path, rows)


def plan_run(args: argparse.Namespace) -> dict[str, Any]:
    """Choose the grid and write the run's plan files (module text)."""
    run = Path(args.run_dir)
    kinds = writer_kinds(args.api_writer, args.agent_writer)
    settings = GridSettings(args.problems_per_cell, args.no_persona_share,
                            args.max_items_per_problem, tuple(args.types),
                            forbidden_pairs=forbidden_pairs(args.forbid))
    listed = set(read_problem_ids(args.problem_ids))
    every = [c for c in read_candidates(Path(args.substrates)) if c.problem_id in listed]
    ids = {c.problem_id for c in every}
    if args.validators:
        ids = _with_validators(ids, Path(args.validators), args.min_validators)
    texts = _texts(Path(args.pool), ids, args.shown_tests)
    hosts = read_hosts(Path(args.hosts)) if args.hosts else None
    items = plan_grid([c for c in every if c.problem_id in texts], kinds, args.seed, settings,
                      hosts)
    used = sorted({i.problem_id for i in items})
    plan = {"seed": args.seed, "settings": settings.to_json(), "shown_tests": args.shown_tests,
            "writer_kinds": [k.__dict__ for k in kinds],
            "inputs": {"substrates_sha256": file_sha256(Path(args.substrates)),
                       "problem_ids_sha256": file_sha256(Path(args.problem_ids)),
                       "pool_sha256": file_sha256(Path(args.pool)),
                       "validators": str(args.validators) if args.validators else None,
                       "min_validators": args.min_validators if args.validators else None,
                       "hosts_sha256": file_sha256(Path(args.hosts)) if args.hosts else None},
            "eligible_problems": len(texts), "candidates": len(every),
            "counts": grid_counts(items)}
    stored = _read_json(run / PLAN_FILE)
    if stored is not None and stored != json.loads(json.dumps(plan)):
        raise WriterError(f"{run / PLAN_FILE} was made with other inputs or settings; "
                          "use a new run folder")
    run.mkdir(parents=True, exist_ok=True)
    _same_or_new(run / ITEMS_FILE, [i.to_json() for i in items], "items")
    _same_or_new(run / PROBLEMS_FILE, [texts[p].to_json() for p in used], "problems")
    if stored is None:
        write_json(run / PLAN_FILE, plan)
        write_json(run / WRITER_MODELS_FILE, {k.name: k.model for k in kinds
                                              if k.mode == MODE_AGENT})
    return plan


# ---------------------------------------------------------------- history and packets

def _judged(folder: Path, number: int, found: Sequence[WrittenTry],
            allow_pending: bool) -> dict[str, Any]:
    """The checker's verdicts of one round; a try without one stops unless ``allow_pending``."""
    path = folder / CHECK_DIR / VERDICTS_FILE
    verdicts = read_verdicts(path) if path.exists() else {}
    missing = sorted(t.try_id for t in found if t.try_id not in verdicts)
    finished = (folder / CHECK_DIR / CHECK_SUMMARY).exists()
    if found and (missing or not finished) and not allow_pending:
        raise WriterError(f"round {number}: the checker has not finished ({len(missing)} tries "
                          f"without a verdict: {', '.join(missing[:5]) or 'none'}; "
                          f"{CHECK_DIR}/{CHECK_SUMMARY} {'present' if finished else 'missing'}); "
                          "run or finish its job (see its checker.txt), or give --allow-pending")
    return verdicts


def _round_history(run: Path, before: int, allow_pending: bool
                   ) -> tuple[list[WrittenTry], list[Malformed], dict[str, Any]]:
    """Tries, malformed replies and verdicts of the rounds before ``before``."""
    tries: list[WrittenTry] = []
    malformed: list[Malformed] = []
    verdicts: dict[str, Any] = {}
    for number in range(1, before):
        folder = round_dir(run, number)
        if not (folder / TRIES_FILE).exists():
            raise WriterError(f"round {number} is not ingested; run ingest for it first")
        found = list(read_tries(folder / TRIES_FILE))
        malformed += map(parse_malformed, _read_lines(folder / MALFORMED_FILE))
        verdicts.update(_judged(folder, number, found, allow_pending))
        tries += found
    return tries, malformed, verdicts


def history_hashes(run: Path, before: int) -> dict[str, str]:
    """sha256 of every file of earlier rounds that the item states are built from."""
    names = (TRIES_FILE, MALFORMED_FILE, MALFORMED_VERDICTS_FILE, f"{CHECK_DIR}/{VERDICTS_FILE}",
             f"{CHECK_DIR}/{CHECK_SUMMARY}")
    return {f"round-{n}/{name}": file_sha256(round_dir(run, n) / name)
            for n in range(1, before) for name in names if (round_dir(run, n) / name).exists()}


def item_states(run: Path, before: int, items: Mapping[str, Item],
                allow_pending: bool = False) -> dict[str, ItemState]:
    tries, malformed, verdicts = _round_history(run, before, allow_pending)
    by_item: dict[str, tuple[list[WrittenTry], list[Malformed]]] = {i: ([], []) for i in items}
    strays = sorted({e.item_id for e in (*tries, *malformed)} - set(items))
    if strays:
        raise WriterError(f"tries of items that are not in {ITEMS_FILE}: {strays[:5]}")
    for attempt in tries:
        by_item[attempt.item_id][0].append(attempt)
    for found in malformed:
        by_item[found.item_id][1].append(found)
    return {i: item_state(items[i], *by_item[i], verdicts) for i in sorted(items)}


def _seal_check(run: Path, number: int) -> None:
    if (round_dir(run, number + 1) / PACKETS_FILE).exists():
        raise WriterError(f"round {number + 1} already has packets; round {number} is sealed")


def _same_prompt(run: Path, number: int, prompt_sha256: str) -> None:
    for earlier in range(1, number):
        found = {p.prompt_sha256 for p in read_packets(round_dir(run, earlier))}
        if found - {prompt_sha256}:
            raise WriterError(f"round {earlier} used another prompt file; a run keeps its prompt")


def agent_text(packet: Packet, reply_file: str) -> str:
    """The packet as text for a Claude agent (the module text of scripts/writer_round.py)."""
    return (f"# Writer packet {packet.packet_id}\n\n"
            f"packet_sha256: {packet.packet_sha256}\n"
            f"item: {packet.item_id}, try {packet.try_number}, round {packet.round_number}\n"
            f"writer kind: {packet.writer_kind} ({packet.model})\n\n"
            f"Answer the user message below as its system message asks. Write your whole reply, "
            f"ending with the JSON object, as plain text into the file {reply_file} (a path "
            f"inside this round's folder) and write nothing else into that file. Use no tool "
            f"except the one that writes that file. Read no other file, run no code, and look "
            f"nothing up: everything the task allows you is in this packet.\n\n"
            f"===== SYSTEM MESSAGE =====\n{packet.system}\n\n"
            f"===== USER MESSAGE =====\n{packet.user}\n\n===== END =====\n")


def write_agent_files(folder: Path, packets: Sequence[Packet]) -> None:
    kinds = sorted({p.writer_kind for p in packets if p.writer_mode == MODE_AGENT})
    for kind in kinds:
        rows = []
        for packet in (p for p in packets if p.writer_kind == kind):
            packet_file = f"{AGENTS_DIR}/{kind}/{packet.packet_id}.md"
            reply_file = f"{REPLIES_DIR}/{kind}/{packet.packet_id}.txt"
            path = folder / packet_file
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(agent_text(packet, reply_file), encoding="utf-8")
            rows.append({"packet_id": packet.packet_id, "packet_sha256": packet.packet_sha256,
                         "item_id": packet.item_id, "try_number": packet.try_number,
                         "writer_kind": kind, "model": packet.model,
                         "packet_file": packet_file, "reply_file": reply_file})
        _write_lines(folder / AGENTS_DIR / kind / INDEX_FILE, rows)


def make_packets(run: Path, number: int, prompt_path: Path,
                 allow_pending: bool = False) -> list[Packet]:
    """The packets of round ``number`` for every open item (module text)."""
    if number < 1:
        raise WriterError("rounds are numbered from 1")
    _seal_check(run, number)
    items, problems = read_items(run), read_problems(run)
    prompt = load_writer_prompt(prompt_path)
    _same_prompt(run, number, prompt.sha256)
    states = item_states(run, number, items, allow_pending)
    absent = sorted({i.problem_id for i in items.values()} - set(problems))
    if absent:
        raise WriterError(f"problems of {ITEMS_FILE} missing from {PROBLEMS_FILE}: {absent[:5]}")
    packets = [build_packet(prompt, items[i], problems[items[i].problem_id], s, number)
               for i, s in states.items() if s.status == OPEN]
    folder = round_dir(run, number)
    folder.mkdir(parents=True, exist_ok=True)
    _same_or_new(folder / PACKETS_FILE, [p.record() for p in packets], "packets")
    _write_lines(folder / STATES_FILE, [s.__dict__ for s in states.values()])
    write_json(folder / HISTORY_FILE, history_hashes(run, number))
    write_agent_files(folder, packets)
    return packets


# ---------------------------------------------------------------- call

def escape_surrogates(text: str) -> str:
    """The text with every lone surrogate written as its escape ``\\udXXX``; else unchanged.

    A JSON reply of the server may decode to a lone surrogate, which no UTF-8 file can hold.
    In prose the escape reads as the same stray text; inside a JSON string of the reply the
    parser decodes it back to the same character, so parsing the escaped text is exact.
    """
    return text.encode("utf-8", "backslashreplace").decode("utf-8")


def _reply_record(packet: Packet, status: str, text: str, error: str | None,
                  result: Any = None, refusals: int = 0) -> dict[str, Any]:
    stored = escape_surrogates(text)
    return {"packet_id": packet.packet_id, "packet_sha256": packet.packet_sha256,
            "writer_kind": packet.writer_kind, "alias": packet.model, "status": status,
            "text": stored, "text_escaped": stored != text, "error": error,
            "refusals": refusals,
            "model_id": getattr(result, "model_id", None),
            "model_reported": getattr(result, "model_reported", None),
            "thinking": getattr(result, "thinking", None),
            "finish_reason": getattr(result, "finish_reason", None),
            "truncated": getattr(result, "truncated", None),
            "usage": result.usage() if result is not None else None,
            "cached": getattr(result, "cached", None),
            "attempts": getattr(result, "attempts", None)}


def call_one(client: ChatClient, packet: Packet, max_tokens: int, temperature: float,
             refused_before: int = 0) -> dict[str, Any]:
    """One packet sent to its model; a refused request or an empty answer is a record."""
    try:
        result = client.chat(packet.model, packet.messages(), max_tokens=max_tokens,
                             temperature=temperature)
    except RequestRejected as err:
        log.warning("%s: request refused: %s", packet.packet_id, err)
        return _reply_record(packet, STATUS_REJECTED, "", str(err)[:ERROR_CHARS],
                             refusals=refused_before + 1)
    except EmptyAnswer as err:
        return _reply_record(packet, STATUS_EMPTY, "", str(err)[:ERROR_CHARS],
                             refusals=refused_before)
    return _reply_record(packet, STATUS_OK, result.text, None, result, refused_before)


def _api_reply_path(folder: Path, kind: str) -> Path:
    return folder / REPLIES_DIR / f"{kind}.jsonl"


def _todo(packets: Sequence[Packet], done: Mapping[str, Mapping[str, Any]]) -> list[Packet]:
    todo = []
    for packet in packets:
        record = done.get(packet.packet_id)
        if record is not None and record["packet_sha256"] != packet.packet_sha256:
            raise WriterError(f"{packet.packet_id}: the stored reply is for another packet")
        if record is None or (record["status"] == STATUS_REJECTED
                              and record["refusals"] < MAX_REFUSALS):
            todo.append(packet)
    return todo


def call_round(args: argparse.Namespace, client: ChatClient | None) -> int:
    """Send every API packet of the round that has no reply yet (module text)."""
    run, number = Path(args.run_dir), args.round
    folder = round_dir(run, number)
    packets = [p for p in read_packets(folder) if p.writer_mode == MODE_API]
    kinds = sorted({p.writer_kind for p in packets})
    unknown = sorted(set(args.writer or ()) - set(kinds))
    if unknown:
        raise WriterError(f"no API packets of writer kind(s) {unknown} in round {number}")
    settings = {"task": models.TASK_WRITER, "max_tokens": args.max_tokens,
                "temperature": args.temperature}
    has_replies = any(_api_reply_path(folder, k).exists() for k in kinds)
    stop = check_fingerprint(folder / CALL_FILE, settings, has_replies)
    if stop is not None:
        raise WriterError(f"refusing to resume: {stop}")
    chat = client or build_client(models.TASK_WRITER, args.cache_dir or run / "llm-cache",
                                  args.rpm)
    for kind in (k for k in kinds if not args.writer or k in args.writer):
        path = _api_reply_path(folder, kind)
        path.parent.mkdir(parents=True, exist_ok=True)
        done = read_records(path, key=lambda r: r["packet_id"])
        todo = _todo([p for p in packets if p.writer_kind == kind], done)
        refused = {pid: r["refusals"] for pid, r in done.items()}
        log.info("%s: %d packets, %d to send", kind, len(done) + len(todo), len(todo))
        try:
            with open(path, "a", encoding="utf-8") as handle:
                run_bounded(iter(todo), lambda p: call_one(chat, p, args.max_tokens,
                                                           args.temperature,
                                                           refused.get(p.packet_id, 0)),
                            handle, args.api_threads, args.api_threads * IN_FLIGHT_PER_THREAD,
                            len(todo))
        except (LLMError, ModelConfigError) as err:
            log.error("stopped: %s. Finished replies are saved; rerun to continue.", err)
            return 2
        finally:
            rewrite_sorted(path, read_records(path, key=lambda r: r["packet_id"]).values(),
                           lambda r: r["packet_id"])
    return 0


# ---------------------------------------------------------------- ingest

def _api_replies(folder: Path, packets: Sequence[Packet]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for kind in sorted({p.writer_kind for p in packets if p.writer_mode == MODE_API}):
        path = _api_reply_path(folder, kind)
        if path.exists():
            out |= read_records(path, key=lambda r: r["packet_id"], repair=False)
    return out


def _served_names(packets: Sequence[Packet], api: Mapping[str, Mapping[str, Any]],
                  pinned: Mapping[str, str]) -> dict[str, str]:
    """The model name of every writer kind; an API kind's must not change over the run."""
    names = dict(pinned)
    for kind in sorted({p.writer_kind for p in packets if p.writer_mode == MODE_API}):
        seen = {r["model_reported"] for r in api.values()
                if r["writer_kind"] == kind and r["model_reported"]}
        if len(seen) > 1 or (seen and kind in names and seen != {names[kind]}):
            raise WriterError(f"writer kind {kind}: the server reported {sorted(seen)}, the run "
                              f"has {names.get(kind)!r}; a changed model needs the lead's decision")
        if seen:
            names[kind] = seen.pop()
    return names


def _reply_text(folder: Path, packet: Packet,
                api: Mapping[str, Mapping[str, Any]]) -> tuple[str, str | None] | None:
    """(status, text or error) of a packet's reply, or None when it has none."""
    if packet.writer_mode == MODE_AGENT:
        path = folder / REPLIES_DIR / packet.writer_kind / f"{packet.packet_id}.txt"
        if not path.exists():
            return None
        raw = path.read_bytes()
        try:
            return STATUS_OK, raw.decode("utf-8")
        except UnicodeDecodeError:
            return STATUS_NOT_UTF8, raw.decode("utf-8", "backslashreplace")
    record = api.get(packet.packet_id)
    if record is None or (record["status"] == STATUS_REJECTED
                          and record["refusals"] < MAX_REFUSALS):
        return None
    if record["packet_sha256"] != packet.packet_sha256:
        raise WriterError(f"{packet.packet_id}: the stored reply is for another packet")
    if record["status"] != STATUS_OK:
        return record["status"], record["error"]
    return (STATUS_TRUNCATED if record["truncated"] else STATUS_OK), record["text"]


def _outcome(packet: Packet, item: Item, reply: tuple[str, str | None],
             names: Mapping[str, str]) -> ParsedTry | Malformed:
    name = names.get(packet.writer_kind)
    if name is None:
        raise WriterError(f"writer kind {packet.writer_kind}: no model name is known yet")
    status, text = reply
    if status in (STATUS_EMPTY, STATUS_REJECTED):
        reason = EMPTY_REPLY if status == STATUS_EMPTY else REQUEST_REJECTED
        return Malformed(packet.packet_id, item.item_id, packet.try_number, item.writer_kind,
                         name, reason, text or f"no reply ({status})", sha256_text(""), "")
    if status == STATUS_NOT_UTF8:
        return Malformed(packet.packet_id, item.item_id, packet.try_number, item.writer_kind,
                         name, BAD_UNICODE, "the reply file is not UTF-8 text (bad bytes are "
                         "stored as escapes)", sha256_text(text or ""), text or "")
    found = parse_reply(text or "", packet, item, name)
    if status == STATUS_TRUNCATED and isinstance(found, Malformed):
        return dataclasses.replace(found, reason=TRUNCATED_REPLY, detail=(
            f"the reply was cut at the token limit ({found.reason}: {found.detail})"))
    return found


def ingest_round(run: Path, number: int, allow_missing: bool) -> None:
    """Turn the round's replies into tries and malformed records (module text)."""
    if run.resolve().parent.name != RUNS_DIR:
        raise WriterError(f"the run folder {run} must sit in a folder named {RUNS_DIR} "
                          f"(~/pcb/{RUNS_DIR}/NAME), where the checker job looks for it")
    _seal_check(run, number)
    folder = round_dir(run, number)
    items, packets = read_items(run), read_packets(folder)
    api = _api_replies(folder, packets)
    replies = {p.packet_id: _reply_text(folder, p, api) for p in packets}
    missing = sorted(k for k, v in replies.items() if v is None)
    if missing and not allow_missing:
        raise WriterError(f"{len(missing)} packets have no reply ({', '.join(missing[:5])}); "
                          "give --allow-missing to keep their tries for a later round")
    names = _served_names(packets, api, _read_json(run / WRITER_MODELS_FILE) or {})
    found = [_outcome(p, items[p.item_id], replies[p.packet_id], names)
             for p in packets if replies[p.packet_id] is not None]
    parsed = sorted((f for f in found if isinstance(f, ParsedTry)),
                    key=lambda f: f.attempt.try_id)
    bad = sorted((f for f in found if isinstance(f, Malformed)), key=lambda f: f.try_id)
    _write_lines(folder / TRIES_FILE, [f.attempt.to_json() for f in parsed])
    _write_lines(folder / META_FILE, [f.meta.to_json() for f in parsed])
    _write_lines(folder / MALFORMED_FILE, [m.to_json() for m in bad])
    _write_lines(folder / MALFORMED_VERDICTS_FILE,
                 [malformed_verdict(m, items[m.item_id]).to_json() for m in bad])
    check_items(read_tries(folder / TRIES_FILE))
    write_json(run / WRITER_MODELS_FILE, names)
    plan = _read_json(run / PLAN_FILE)
    if plan is None:
        raise WriterError(f"{run / PLAN_FILE} does not exist")
    (folder / CHECKER_FILE).write_text(checker_command(run, number, plan["shown_tests"],
                                                       plan["inputs"]["pool_sha256"]),
                                       encoding="utf-8")
    log.info("round %d: %d packets, %d tries, %d malformed, %d without a reply", number,
             len(packets), len(parsed), len(bad), len(missing))


def checker_command(run: Path, number: int, shown_tests: int, pool_sha256: str) -> str:
    """The checker job of this round, to run from ~/pcb, with RUN in ~/pcb/runs; it first
    checks that the job's pool is the pool of the plan."""
    name = run.resolve().name
    prior = []
    for earlier in range(1, number):
        folder = round_dir(run, earlier)
        if (folder / TRIES_FILE).exists() and (folder / TRIES_FILE).stat().st_size:
            prior.append(f"runs/{name}/round-{earlier}/{CHECK_DIR}/{VERDICTS_FILE}")
        if (folder / MALFORMED_VERDICTS_FILE).exists() \
                and (folder / MALFORMED_VERDICTS_FILE).stat().st_size:
            prior.append(f"runs/{name}/round-{earlier}/{MALFORMED_VERDICTS_FILE}")
    extra = ([f"--shown-tests {shown_tests}"] if shown_tests != DEFAULT_SHOWN_TESTS else [])
    extra += ["--prior-verdicts " + " ".join(prior)] if prior else []
    line = " ".join([f'echo "{pool_sha256}  {CLUSTER_POOL}" | sha256sum --check --quiet - &&',
                     f"sbatch {SBATCH} runs/{name}/round-{number}/{TRIES_FILE}",
                     f"{name}/round-{number}/{CHECK_DIR}", *extra])
    return (f"# Round {number} of run {name}: run from ~/pcb on the cluster, with this run in "
            f"~/pcb/runs/{name}.\n{line}\n")


# ---------------------------------------------------------------- summary

def summarise_round(packets: Sequence[Packet], replied: set[str], malformed: Sequence[Malformed],
                    tries: Sequence[WrittenTry]) -> dict[str, Any]:
    """Packets, replies, malformed replies and tries per writer kind, type and persona."""
    bad = {m.packet_id for m in malformed}
    tried = {f"{t.item_id}-t{t.try_number}" for t in tries}

    def counts(group: Sequence[Packet]) -> dict[str, int]:
        ids = {p.packet_id for p in group}
        return {"packets": len(ids), "replies": len(ids & replied), "malformed": len(ids & bad),
                "tries": len(ids & tried)}

    out: dict[str, Any] = {"all": counts(packets)}
    for group, attribute in GROUPS:
        keys = sorted({getattr(p, attribute) or NO_PERSONA for p in packets})
        out[group] = {k: counts([p for p in packets if (getattr(p, attribute) or NO_PERSONA) == k])
                      for k in keys}
    return out


def _states_summary(folder: Path) -> dict[str, Any]:
    rows = _read_lines(folder / STATES_FILE) if (folder / STATES_FILE).exists() else []
    return {"by_status": dict(sorted(Counter(r["status"] for r in rows).items())),
            "closed_or_pending_by_reason": dict(sorted(Counter(r["reason"] for r in rows
                                                               if r["reason"]).items()))}


def render_summary(number: int, summary: Mapping[str, Any]) -> str:
    states = summary["items_before_round"]
    lines = [f"# Writer round {number}", "",
             f"Items before the round by status: {states['by_status']}; closed or pending by "
             f"reason: {states['closed_or_pending_by_reason'] or 'none'}.", "",
             "| Group | Value | " + " | ".join(c.capitalize() for c in COUNTS) + " |",
             "|---|---|" + "---|" * len(COUNTS)]
    rows = [("all", "", summary["all"])]
    rows += [(g, k, s) for g, _ in GROUPS for k, s in summary[g].items()]
    lines += [f"| {g} | {k} | " + " | ".join(str(s[c]) for c in COUNTS) + " |"
              for g, k, s in rows]
    return "\n".join(lines) + "\n"


def write_summary(run: Path, number: int, command: str) -> dict[str, Any]:
    folder = round_dir(run, number)
    packets = read_packets(folder)
    api = _api_replies(folder, packets)
    replied = {p.packet_id for p in packets if _reply_text(folder, p, api) is not None}
    malformed = ([parse_malformed(r) for r in _read_lines(folder / MALFORMED_FILE)]
                 if (folder / MALFORMED_FILE).exists() else [])
    tries = read_tries(folder / TRIES_FILE) if (folder / TRIES_FILE).exists() else ()
    summary = {"round": number, "last_command": command,
               "items_before_round": _states_summary(folder),
               **summarise_round(packets, replied, malformed, tries)}
    write_json(folder / SUMMARY_JSON, summary)
    (folder / SUMMARY_MD).write_text(render_summary(number, summary), encoding="utf-8")
    write_manifest(run, number, command)
    return summary


# ---------------------------------------------------------------- main

def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Writer rounds of round 2 (step 1a).")
    sub = parser.add_subparsers(dest="command", required=True)
    plan = sub.add_parser("plan", help="write the items of the grid")
    plan.add_argument("--run-dir", required=True)
    plan.add_argument("--substrates", required=True, help="substrates.jsonl")
    plan.add_argument("--pool", required=True, help="pool.jsonl (the checker's pool)")
    eligible = plan.add_mutually_exclusive_group(required=True)
    eligible.add_argument("--validators", metavar="DIR", help="validators dir (legality-v1)")
    eligible.add_argument("--all-problems", action="store_true",
                          help="every problem of the substrates file is eligible")
    plan.add_argument("--problem-ids", required=True, metavar="FILE",
                      help="the pilot's problem list (prepare_round_problems.py pilot-ids)")
    plan.add_argument("--min-validators", type=int, default=MIN_VALIDATORS)
    plan.add_argument("--hosts", metavar="FILE", help="types each problem can host")
    plan.add_argument("--seed", required=True)
    plan.add_argument("--api-writer", action="append", default=[], metavar="ALIAS")
    plan.add_argument("--agent-writer", action="append", default=[], metavar="NAME=MODEL")
    plan.add_argument("--problems-per-cell", type=int, default=DEFAULT_PROBLEMS_PER_CELL)
    plan.add_argument("--no-persona-share", type=float, default=DEFAULT_NO_PERSONA_SHARE)
    plan.add_argument("--max-items-per-problem", type=int, default=DEFAULT_MAX_PER_PROBLEM)
    plan.add_argument("--types", nargs="+", default=list(TYPES), choices=TYPES)
    plan.add_argument("--forbid", action="append", default=[], metavar="TYPE=PERSONA",
                      help="a type and persona pair that the grid never plans")
    plan.add_argument("--shown-tests", type=int, default=DEFAULT_SHOWN_TESTS)
    for name, text in (("packets", "write the packets of a round"),
                       ("call", "send the API packets of a round"),
                       ("ingest", "turn the replies of a round into tries")):
        command = sub.add_parser(name, help=text)
        command.add_argument("--run-dir", required=True)
        command.add_argument("--round", type=int, required=True)
        if name == "packets":
            command.add_argument("--prompt", default=str(DEFAULT_PROMPT))
            command.add_argument("--allow-pending", action="store_true",
                                 help="go on while earlier tries have no verdict (they wait)")
        if name == "ingest":
            command.add_argument("--allow-missing", action="store_true")
        if name == "call":
            _call_args(command)
    return parser.parse_args(argv)


def _call_args(command: argparse.ArgumentParser) -> None:
    command.add_argument("--writer", action="append", metavar="KIND",
                         help="only these API writer kinds (default: all)")
    command.add_argument("--rpm", type=float, default=DEFAULT_RPM)
    command.add_argument("--api-threads", type=int, default=DEFAULT_API_THREADS)
    command.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    command.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    command.add_argument("--cache-dir", default=None, help="default: RUN/llm-cache")


def _dispatch(args: argparse.Namespace, client: ChatClient | None) -> int:
    run = Path(args.run_dir)
    if args.command == "plan":
        plan = plan_run(args)
        log.info("planned %d items on %d problems", plan["counts"]["items"],
                 plan["counts"]["problems"])
        return 0
    if args.command == "packets":
        packets = make_packets(run, args.round, Path(args.prompt), args.allow_pending)
        log.info("round %d: %d packets", args.round, len(packets))
    elif args.command == "call":
        if args.api_threads < 1 or args.rpm <= 0 or args.max_tokens < 1:
            raise WriterError("--api-threads and --max-tokens must be >= 1, --rpm > 0")
        if call_round(args, client) != 0:
            write_summary(run, args.round, args.command)
            return 2
    else:
        ingest_round(run, args.round, args.allow_missing)
    write_summary(run, args.round, args.command)
    return 0


def main(argv: Sequence[str] | None = None, client: ChatClient | None = None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    quiet_http_logs()
    try:
        return _dispatch(args, client)
    except (WriterError, TryError, PromptError, LegalityError, ModelConfigError, GenError,
            OSError) as err:
        log.error("stopped: %s", err)
        return 2

