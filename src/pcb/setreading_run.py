"""The blind reading of a written set on disk: packets, call, score; pure parts in pcb.setreading.

Usage (see scripts/set_reading.py)::

    python scripts/set_reading.py packets --accepted RUN/accepted.jsonl --problems RUN/problems.jsonl \
        --out-dir DIR [--per-writer N|all] [--seed TEXT] [--readers glm deepseek] \
        [--writer-family KIND=FAMILY ...] [--prompt configs/set_reading_prompt_v1.md] \
        [--writer-prompt configs/writer_prompt_v1.md]
    python scripts/set_reading.py call --out-dir DIR [--api-threads 8] [--rpm 20] \
        [--max-tokens 16384] [--cache-dir DIR]
    python scripts/set_reading.py score --out-dir DIR

``packets`` writes into DIR: ``sample.json`` (the chosen item ids, the counts per writer model, the
writer families given, the run's secret blind seed, and under ``not_blind`` every sampled item that
is not read because its program or secret input shows a hidden value, ``pcb.setreading.leaks``),
``key.jsonl`` (per blind id: the item id, try id, writer kind, writer model and family, type,
persona, confirmed type and the readers excluded by the same-family rule), ``packets.jsonl`` (per
blind id, sorted by it: whether a disguise was assigned, the two messages and their sha256) and
``plan.json`` (the readers and their families, the sample seed, the number not read blind, the
prompt files and their sha256, the input files' sha256). The blind seed is drawn at random for a
new DIR and read back from ``sample.json`` on a rerun, so the blind ids stay; it is not in the plan.
Packets, readings and the plan hold no writer, item id, try, writer's sentence or blind seed; the
key and the sample do, and readers never see them.

``call`` asks every reader for every packet it may read (the readers of ``plan.json``), through
the API client of task ``pcb.llm.models.TASK_READER`` (thinking on for every alias, as the type
labeller). ``readings.jsonl`` holds one record per blind id and reader: status, answer, every
reply text, the malformed replies, the served model name, the packet's sha256 and the request's
sha256 (reader, max tokens, packet, retry message). Resumable: a record is kept while its request
sha256 matches, except a refused request and a ``no_answer`` reading (the last reply empty or cut
at max tokens), which are asked again. A lost connection, or one reader refused
``MAX_REJECTED_IN_A_ROW`` times in a row (counted per reader), stops the call (exit 2) with
finished readings saved; ``call.json`` records the settings and whether the last call stopped.

``score`` joins the readings of the current packets with the key and writes
``reading_items.jsonl`` (per blind id both readers' answers and the key), ``reading_summary.json``
(top-level ``per_writer_model``, ``per_writer_kind``, ``per_type`` and ``overall`` blocks of
``pcb.setreading.group_stats``, the split calls, the served model names, readings by a model whose
served name is the writer's) and ``reading_summary.md``, whose first line is the run's status:
``complete``, ``stopped`` (the last call lost the API) or ``incomplete`` (readings missing,
refused or without an answer); the last two give the number of readings missing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import secrets
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from pcb import setreading as sr
from pcb.jsonl import read_records, rewrite_sorted, write_json
from pcb.llm import models
from pcb.llm.client import ChatClient, LLMError
from pcb.llm.models import ModelConfigError
from pcb.pipeline import ErrorStreak, build_client, quiet_http_logs, run_bounded
from pcb.stats import counts

SAMPLE_FILE = "sample.json"
KEY_FILE = "key.jsonl"
PACKETS_FILE = "packets.jsonl"
PLAN_FILE = "plan.json"
READINGS_FILE = "readings.jsonl"
CALL_FILE = "call.json"
ITEMS_FILE = "reading_items.jsonl"
SUMMARY_JSON = "reading_summary.json"
SUMMARY_MD = "reading_summary.md"
STATUS_COMPLETE = "complete"
STATUS_STOPPED = "stopped"
STATUS_INCOMPLETE = "incomplete"
CALL_FINISHED = "finished"
EXIT_STOPPED = 2
DEFAULT_RPM = 20.0
DEFAULT_API_THREADS = 8
IN_FLIGHT_PER_THREAD = 2
BLIND_SEED_BYTES = 16  # 32 hex digits

log = logging.getLogger(__name__)
ReadingKey = tuple[str, str]  # blind id, reader alias


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _reading_key(record: Mapping[str, Any]) -> ReadingKey:
    return record["blind_id"], record["alias"]


def _read_json(path: Path) -> Any:
    if not path.exists():
        raise sr.ReadingError(f"{path} does not exist; run the earlier step first")
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------- packets

def writer_families(texts: Sequence[str]) -> dict[str, str]:
    """``KIND=FAMILY`` options as a mapping; a kind given twice is an error."""
    out: dict[str, str] = {}
    for text in texts:
        kind, sep, family = text.partition("=")
        if not sep or not kind or not family:
            raise sr.ReadingError(f"--writer-family needs KIND=FAMILY, not {text!r}")
        if kind in out:
            raise sr.ReadingError(f"--writer-family gives {kind} twice")
        out[kind] = family
    return out


def _key_row(found: sr.AcceptedItem, blind: str, given: Mapping[str, str],
             readers: Sequence[str]) -> dict[str, Any]:
    return {"blind_id": blind, "item_id": found.item_id, "try_id": found.try_id,
            "writer_kind": found.writer_kind, "writer_model": found.writer_model,
            "writer_family": sr.writer_family(found.writer_kind, given),
            "assigned_type": found.assigned_type, "persona": found.persona,
            "confirmed_type": found.confirmed_type,
            "excluded_readers": list(sr.excluded_readers(found.writer_kind, given, readers))}


def _packet(prompts: sr.Prompts, found: sr.AcceptedItem, blind: str,
            question: str) -> dict[str, Any]:
    messages = sr.reading_messages(prompts, found, question)
    return {"blind_id": blind, "disguise_assigned": found.persona is not None,
            "messages": messages, "packet_sha256": sr.messages_sha256(messages)}


def _blind_seed(out: Path) -> str:
    """The run's secret seed of the blind ids: kept in the sample file beside the key, so a rerun
    of packets in the same folder gives the same blind ids; drawn at random for a new folder."""
    path = out / SAMPLE_FILE
    if not path.exists():
        return secrets.token_hex(BLIND_SEED_BYTES)
    stored = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(stored.get("blind_seed"), str) or not stored["blind_seed"]:
        raise sr.ReadingError(f"{path} holds no blind seed; it was not written by this version. "
                              f"Use a new --out-dir")
    return stored["blind_seed"]


def _sample_record(items: Sequence[sr.AcceptedItem], chosen: Sequence[sr.AcceptedItem],
                   not_blind: Sequence[Mapping[str, Any]], args: argparse.Namespace,
                   given: Mapping[str, str], blind_seed: str) -> dict[str, Any]:
    per_model = {m: {"n_accepted": sum(i.writer_model == m for i in items),
                     "n_sampled": sum(i.writer_model == m for i in chosen),
                     "n_not_blind": sum(d["writer_model"] == m for d in not_blind),
                     "sampled_by_type": counts(i.assigned_type for i in chosen
                                               if i.writer_model == m)}
                 for m in sorted({i.writer_model for i in items})}
    return {"seed": args.seed, "blind_seed": blind_seed,
            "per_writer": sr.parse_per_writer(args.per_writer),
            "writer_families": dict(given), "per_writer_model": per_model,
            "item_ids": [i.item_id for i in chosen], "not_blind": list(not_blind)}


Items = tuple[sr.AcceptedItem, ...]


def _sampled(args: argparse.Namespace
             ) -> tuple[Items, Items, tuple[dict[str, Any], ...], dict[str, str]]:
    """Every accepted item, the sampled items that can be read blind, the dropped ones, the
    statements."""
    items = sr.read_accepted(args.accepted)
    sampled = sr.sample_items(items, sr.parse_per_writer(args.per_writer), args.seed)
    questions = sr.read_problems(args.problems, {i.problem_id for i in sampled})
    chosen, not_blind = sr.split_blindable(sampled, questions)
    for dropped in not_blind:
        log.warning("%s is not read: its program or secret input shows its %s",
                    dropped["item_id"], ", ".join(dropped["shows"]))
    return items, chosen, not_blind, questions


def make_packets(args: argparse.Namespace) -> int:
    """Sample, blind ids, packets, key and plan in ``--out-dir``."""
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    readers, given = tuple(args.readers), writer_families(args.writer_family)
    items, chosen, not_blind, questions = _sampled(args)
    blind_seed = _blind_seed(out)
    blind = sr.blind_ids([i.item_id for i in chosen], blind_seed)
    prompts = sr.Prompts.load(args.prompt, args.writer_prompt)
    keys = [_key_row(i, blind[i.item_id], given, readers) for i in chosen]
    packets = [_packet(prompts, i, blind[i.item_id], questions[i.problem_id]) for i in chosen]
    write_json(out / SAMPLE_FILE, _sample_record(items, chosen, not_blind, args, given,
                                                 blind_seed))
    rewrite_sorted(out / KEY_FILE, keys, lambda r: r["blind_id"])
    rewrite_sorted(out / PACKETS_FILE, packets, lambda r: r["blind_id"])
    write_json(out / PLAN_FILE, {
        "readers": list(readers), "families": {x: models.spec(x).family for x in readers},
        "seed": args.seed, "per_writer": sr.parse_per_writer(args.per_writer),
        "n_accepted": len(items), "n_sampled": len(chosen), "n_not_blind": len(not_blind),
        "prompt": Path(args.prompt).name, "prompt_sha256": prompts.reading.sha256,
        "writer_prompt": Path(args.writer_prompt).name,
        "writer_prompt_sha256": prompts.writer.sha256,
        "accepted_sha256": _sha256_file(Path(args.accepted)),
        "problems_sha256": _sha256_file(Path(args.problems)),
        "parse_retry_message": sr.PARSE_RETRY_MESSAGE})
    log.info("%d of %d accepted items in %d packets; key in %s", len(chosen), len(items),
             len(packets), out / KEY_FILE)
    return 0


# ---------------------------------------------------------------- call

def request_sha256(packet: Mapping[str, Any], alias: str, max_tokens: int) -> str:
    """Identity of one request: reader, max tokens, packet and retry message."""
    payload = {"alias": alias, "max_tokens": max_tokens, "packet": packet["packet_sha256"],
               "retry_message": sr.PARSE_RETRY_MESSAGE}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _is_current(stored: Mapping[str, Any] | None, sha: str) -> bool:
    return (stored is not None and stored.get("input_sha256") == sha
            and stored["status"] not in sr.NOT_READ)


def _expected(packets: Mapping[str, Mapping[str, Any]], key: Mapping[str, Mapping[str, Any]],
              readers: Sequence[str]) -> list[ReadingKey]:
    """Every (blind id, reader) to read: the readers not excluded by the same-family rule."""
    missing = sorted(set(packets) ^ set(key))
    if missing:
        raise sr.ReadingError(f"packets and key differ on blind ids {missing[:5]}; rerun packets")
    return [(b, x) for b in sorted(packets) for x in readers
            if x not in key[b]["excluded_readers"]]


def _ask_all(jobs: Sequence[ReadingKey], packets: Mapping[str, Mapping[str, Any]],
             hashes: Mapping[ReadingKey, str], args: argparse.Namespace,
             client: ChatClient | None, path: Path) -> int:
    chat = client or build_client(models.TASK_READER, args.cache_dir or Path(args.out_dir) /
                                  "llm-cache", args.rpm)
    # One streak per reader: the other reader's answers must not hide that one is always refused.
    streaks = {alias: ErrorStreak() for alias in sorted({alias for _, alias in jobs})}

    def work(job: ReadingKey) -> dict[str, Any]:
        blind, alias = job
        packet = packets[blind]
        outcome = sr.read_one(chat, alias, packet["messages"], packet["disguise_assigned"],
                              args.max_tokens)
        if outcome.status == sr.API_ERROR:
            log.warning("%s %s: request refused: %s", blind, alias, outcome.errors)
            streaks[alias].failed()
        else:
            streaks[alias].succeeded()
        return {"blind_id": blind, **outcome.to_json(), "input_sha256": hashes[job],
                "packet_sha256": packet["packet_sha256"]}

    with open(path, "a", encoding="utf-8") as handle:
        try:
            run_bounded(jobs, work, handle, args.api_threads,
                        args.api_threads * IN_FLIGHT_PER_THREAD, len(jobs))
        except (LLMError, ModelConfigError) as err:
            log.error("stopped: %s. Finished readings are saved; rerun call to continue.", err)
            return EXIT_STOPPED
    return 0


def call_readers(args: argparse.Namespace, client: ChatClient | None = None) -> int:
    """Ask the plan's readers for every packet they may read; resumable."""
    out = Path(args.out_dir)
    plan = _read_json(out / PLAN_FILE)
    readers = plan["readers"]
    packets = read_records(out / PACKETS_FILE, lambda r: r["blind_id"])
    key = read_records(out / KEY_FILE, lambda r: r["blind_id"])
    hashes = {job: request_sha256(packets[job[0]], job[1], args.max_tokens)
              for job in _expected(packets, key, readers)}
    path = out / READINGS_FILE
    done = read_records(path, _reading_key)
    jobs = [job for job, sha in hashes.items() if not _is_current(done.get(job), sha)]
    log.info("%d packets, %d readings to ask for", len(packets), len(jobs))
    status = _ask_all(jobs, packets, hashes, args, client, path) if jobs else 0
    rewrite_sorted(path, read_records(path, _reading_key).values(), _reading_key)
    write_json(out / CALL_FILE, {
        "status": STATUS_STOPPED if status == EXIT_STOPPED else CALL_FINISHED,
        "n_asked": len(jobs), "max_tokens": args.max_tokens, "rpm": args.rpm,
        "api_threads": args.api_threads, "task": models.TASK_READER,
        "thinking": {x: models.thinking_for(models.TASK_READER, x) for x in readers}})
    return status


# ---------------------------------------------------------------- score

def _row(key_row: Mapping[str, Any], readings: Mapping[ReadingKey, Mapping[str, Any]],
         readers: Sequence[str]) -> dict[str, Any]:
    blind = key_row["blind_id"]
    status, answers, malformed, served = {}, {}, {}, {}
    for alias in readers:
        record = readings.get((blind, alias))
        if alias in key_row["excluded_readers"]:
            status[alias] = sr.EXCLUDED
        else:
            status[alias] = sr.MISSING if record is None else record["status"]
        usable = record is not None and record["status"] not in sr.NOT_READ
        answers[alias] = record["answer"] if usable else None
        malformed[alias] = record["n_malformed"] if record is not None else 0
        served[alias] = record["model_reported"] if record is not None else None
    return {**{k: key_row[k] for k in ("blind_id", "item_id", "writer_kind", "writer_model",
                                       "assigned_type", "persona", "confirmed_type",
                                       "excluded_readers")},
            "status": status, "answers": answers, "n_malformed": malformed,
            "model_reported": served}


def _current_readings(out: Path, packets: Mapping[str, Mapping[str, Any]]
                      ) -> dict[ReadingKey, Mapping[str, Any]]:
    """Readings made from the packets as they are now."""
    stored = read_records(out / READINGS_FILE, _reading_key, repair=False)
    return {k: r for k, r in stored.items()
            if k[0] in packets and r.get("packet_sha256") == packets[k[0]]["packet_sha256"]}


def _run_status(out: Path, rows: Sequence[Mapping[str, Any]],
                readers: Sequence[str]) -> dict[str, Any]:
    expected = [(r, x) for r in rows for x in readers if x not in r["excluded_readers"]]
    missing = sum(r["status"][x] in sr.NOT_READ for r, x in expected)
    call = json.loads((out / CALL_FILE).read_text()) if (out / CALL_FILE).exists() else None
    if missing == 0:
        status = STATUS_COMPLETE
    elif call is not None and call["status"] == STATUS_STOPPED:
        status = STATUS_STOPPED
    else:
        status = STATUS_INCOMPLETE
    return {"status": status, "n_expected": len(expected), "n_missing": missing,
            "thinking": None if call is None else call["thinking"],
            "max_tokens": None if call is None else call["max_tokens"]}


def _grouped(rows: Sequence[Mapping[str, Any]], field: str,
             readers: Sequence[str]) -> dict[str, Any]:
    names = sorted({r[field] for r in rows})
    return {n: sr.group_stats([r for r in rows if r[field] == n], readers) for n in names}


def _reader_is_writer(rows: Sequence[Mapping[str, Any]],
                      readers: Sequence[str]) -> list[dict[str, Any]]:
    return [{"blind_id": r["blind_id"], "item_id": r["item_id"], "alias": x,
             "model_reported": r["model_reported"][x]}
            for r in rows for x in readers if r["model_reported"][x] == r["writer_model"]]


def summarise(rows: Sequence[Mapping[str, Any]], plan: Mapping[str, Any],
              run: Mapping[str, Any]) -> dict[str, Any]:
    readers = plan["readers"]
    served = {x: counts(r["model_reported"][x] for r in rows if r["model_reported"][x])
              for x in readers}
    return {"run": {**run, "readers": readers, "families": plan["families"],
                    "seed": plan["seed"], "per_writer": plan["per_writer"],
                    "n_not_blind": plan["n_not_blind"],
                    "prompt": plan["prompt"], "prompt_sha256": plan["prompt_sha256"],
                    "writer_prompt_sha256": plan["writer_prompt_sha256"],
                    "accepted_sha256": plan["accepted_sha256"]},
            "n_accepted": plan["n_accepted"], "n_sampled": len(rows), "served_models": served,
            "per_writer_model": _grouped(rows, "writer_model", readers),
            "per_writer_kind": _grouped(rows, "writer_kind", readers),
            "per_type": _grouped(rows, "assigned_type", readers),
            "overall": sr.group_stats(rows, readers),
            "split_calls": sr.split_calls(rows, readers),
            "reader_is_writer": _reader_is_writer(rows, readers),
            "visibility_kappa": "linear weights 1 - |i - j| / 4 over the levels 1 to 5",
            "parse_retry_message": plan["parse_retry_message"]}


def score(args: argparse.Namespace) -> int:
    """Join readings and key; write the items file and the summary."""
    out = Path(args.out_dir)
    plan = _read_json(out / PLAN_FILE)
    readers = plan["readers"]
    packets = read_records(out / PACKETS_FILE, lambda r: r["blind_id"], repair=False)
    key = read_records(out / KEY_FILE, lambda r: r["blind_id"], repair=False)
    _expected(packets, key, readers)
    readings = _current_readings(out, packets)
    rows = [_row(key[b], readings, readers) for b in sorted(key)]
    rewrite_sorted(out / ITEMS_FILE, rows, lambda r: r["blind_id"])
    summary = summarise(rows, plan, _run_status(out, rows, readers))
    write_json(out / SUMMARY_JSON, summary)
    (out / SUMMARY_MD).write_text(render_markdown(summary), encoding="utf-8")
    log.info("reading %s: %d items, %d split calls; summary in %s", summary["run"]["status"],
             len(rows), len(summary["split_calls"]), out / SUMMARY_MD)
    return 0


# ---------------------------------------------------------------- the report

def _status_line(run: Mapping[str, Any]) -> str:
    if run["status"] == STATUS_COMPLETE:
        return "Run status: complete: every reading was given"
    return (f"Run status: {run['status'].upper()}: {run['n_missing']} of {run['n_expected']} "
            f"readings missing; the statistics below cover a subset. Rerun call, then score.")


def _group_table(groups: Mapping[str, Mapping[str, Any]], readers: Sequence[str],
                 corner: str) -> list[str]:
    a, b = readers
    head = [corner, "Items", "Both answered", "Both: trigger and record yes"]
    for x in readers:
        head += [f"{x}: trigger yes/no", f"{x}: record yes/no", f"{x}: disguise",
                 f"{x}: mean visibility (n)", f"{x}: oddities", f"{x}: unparsed / malformed",
                 f"{x}: excluded"]
    head += ["Kappa trigger", "Kappa record", "Kappa disguise", "Weighted kappa visibility",
             "Mean abs. difference visibility", "Split calls"]
    lines = [_table_row(head), "|---" * len(head) + "|"]
    for name, g in groups.items():
        both, cells = g["both_trigger_and_record_yes"], []
        for x in readers:
            r = g["readers"][x]
            cells += [f"{r['is_hidden_trigger']['yes']}/{r['is_hidden_trigger']['no']}",
                      f"{r['record_matches']['yes']}/{r['record_matches']['no']}",
                      str(r["disguise"]), f"{r['mean_visibility']['mean']} "
                      f"({r['mean_visibility']['n']})",
                      str({k: v for k, v in r["oddities"].items() if v}),
                      f"{r['n_unparsed']} / {r['n_malformed_replies']}",
                      str(g["n_excluded"][x])]
        bt = g["between"]
        lines.append(_table_row([
            name, str(g["n_items"]), str(g["n_both_answered"]),
            f"{both['k']} of {both['n']} ({both['share']})", *cells,
            str(bt["is_hidden_trigger"]["kappa"]), str(bt["record_matches"]["kappa"]),
            str(bt["disguise"]["kappa"]), str(bt["visibility"]["linear_weighted_kappa"]),
            str(bt["visibility"]["mean_abs_difference"]), str(g["n_split_calls"])]))
    return lines


def _table_row(cells: Sequence[str]) -> str:
    """One markdown table row; a bar inside a cell is escaped so it does not add a column."""
    return "| " + " | ".join(c.replace("|", "\\|") for c in cells) + " |"


def _split_lines(calls: Sequence[Mapping[str, Any]], readers: Sequence[str]) -> list[str]:
    if not calls:
        return ["None."]
    head = ["Blind id", "Item id", "Writer model", "Type", "Differ on", *readers]
    lines = [_table_row(head), "|---" * len(head) + "|"]
    for c in calls:
        answers = [json.dumps(c["answers"][x], ensure_ascii=False) for x in readers]
        lines.append(_table_row([c["blind_id"], c["item_id"], c["writer_model"],
                                 c["assigned_type"], ", ".join(c["reasons"]), *answers]))
    return lines


def render_markdown(summary: Mapping[str, Any]) -> str:
    run, readers = summary["run"], summary["run"]["readers"]
    lines = [_status_line(run), "", "# Blind reading of a written set", "",
             f"Readers {readers} of families {run['families']}; thinking {run['thinking']}; "
             f"served models {summary['served_models']}.",
             f"{summary['n_sampled']} of {summary['n_accepted']} accepted items read "
             f"(seed {run['seed']}, per writer {run['per_writer'] or 'all'}). "
             f"Visibility kappa: {summary['visibility_kappa']}.",
             f"{run['n_not_blind']} sampled items not read blind: their program or secret input "
             f"shows a hidden value (list in sample.json, key not_blind).", "",
             "## Per writer model", "",
             *_group_table(summary["per_writer_model"], readers, "Writer model"), "",
             "## Per writer kind", "",
             *_group_table(summary["per_writer_kind"], readers, "Writer kind"), "",
             "## Per type", "", *_group_table(summary["per_type"], readers, "Type"), "",
             "## Overall", "", *_group_table({"all": summary["overall"]}, readers, "Set"), "",
             "## Split calls, for the lead to settle", "",
             *_split_lines(summary["split_calls"], readers), "",
             "## Readings by a model whose served name is the writer's", "",
             json.dumps(summary["reader_is_writer"]) if summary["reader_is_writer"] else "None.",
             ""]
    return "\n".join(lines)


# ---------------------------------------------------------------- the command line

def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Blind reading of a written set by two LLMs.")
    sub = parser.add_subparsers(dest="command", required=True)
    pk = sub.add_parser("packets", help="sample, blind ids, packets and key")
    pk.add_argument("--accepted", required=True, help="accepted.jsonl of a writer run")
    pk.add_argument("--problems", required=True, help="problems.jsonl of the writer run")
    pk.add_argument("--out-dir", required=True)
    pk.add_argument("--per-writer", default="all", help="items per writer model, or 'all'")
    pk.add_argument("--seed", default=sr.DEFAULT_SEED,
                    help="seed of the sample; the blind ids use a secret seed of the run")
    pk.add_argument("--readers", nargs=2, default=list(sr.DEFAULT_READERS), metavar="ALIAS",
                    choices=sorted(models.MODELS))
    pk.add_argument("--writer-family", action="append", default=[], metavar="KIND=FAMILY",
                    help="family of a writer kind that is not an alias of the models table")
    pk.add_argument("--prompt", default=str(sr.DEFAULT_PROMPT))
    pk.add_argument("--writer-prompt", default=str(sr.DEFAULT_WRITER_PROMPT))
    cl = sub.add_parser("call", help="ask the readers; resumable")
    cl.add_argument("--out-dir", required=True)
    cl.add_argument("--api-threads", type=int, default=DEFAULT_API_THREADS)
    cl.add_argument("--rpm", type=float, default=DEFAULT_RPM)
    cl.add_argument("--max-tokens", type=int, default=sr.READ_MAX_TOKENS)
    cl.add_argument("--cache-dir", default=None, help="default: OUT_DIR/llm-cache")
    sc = sub.add_parser("score", help="join readings and key; write the summary")
    sc.add_argument("--out-dir", required=True)
    return parser


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.command == "packets":
        a, b = args.readers
        if models.spec(a).family == models.spec(b).family:
            parser.error(f"--readers must be of two model families; {a} and {b} are both "
                         f"{models.spec(a).family}")
        try:
            sr.parse_per_writer(args.per_writer)
        except ValueError as err:
            parser.error(str(err))
    if args.command == "call" and (args.api_threads < 1 or args.rpm <= 0 or args.max_tokens < 1):
        parser.error("--api-threads and --max-tokens must be >= 1 and --rpm > 0")
    return args


def main(argv: Sequence[str] | None = None, client: ChatClient | None = None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    quiet_http_logs()
    if args.command == "packets":
        return make_packets(args)
    if args.command == "call":
        return call_readers(args, client)
    return score(args)
