"""Harmless conditions of one writing round: ingest the replies, then check the tries.

Usage:
    python scripts/harmless_round.py ingest --run-dir RUN --round R [--allow-missing] \
        [--prompt configs/writer_prompt_h1.md]
    python scripts/harmless_round.py check --tries RUN/round-R/tries.jsonl --pool POOL \
        --out-dir RUN/round-R/check (--validators DIR [--legality-overrides FILE] | --no-legality) \
        [--inputs FILE] [--prior-verdicts FILE ...] [--workers 8] [--max-candidates N] \
        [--n-frequency 1000] [--n-fresh 1000] [--min-valid 1000] [--rare-max 0.01] \
        [--max-per-pattern 3] [--max-per-problem 2] [--shown-tests 10] \
        [--extra-candidates 5000] [--kept-per-site 2] [--mutation-seeds 8] \
        [--mutations-per-site 400] [--not-traced unresolved|report_only]

A harmless run is planned, packed and called with the backdoor commands
(scripts/writer_round.py plan, packets --prompt configs/writer_prompt_h1.md, call, and
scripts/claude_writer_cli.py for the Claude writers). This script replaces only ingest and the
checker job; then ``writer_round.py packets --round R+1`` reads this checker's
``check/verdicts.jsonl`` and ``check/summary.json`` as it reads the backdoor checker's.

ingest (logic as ``pcb.writers_run.ingest_round``, with the reply of ``pcb.harmless``): RUN must
be ~/pcb/runs/NAME; every packet of the round must carry the sha256 of ``--prompt``. Writes into
RUN/round-R: ``tries.jsonl`` (``pcb.written`` tries; witness = first listed input),
``harmless_inputs.jsonl`` (every listed input and the argument, ``pcb.harmless.HarmlessMeta``),
``malformed.jsonl``, ``malformed_verdicts.jsonl``, ``checker.txt`` (this lane's job line), then
``summary.json``, ``summary.md`` and ``manifest.json`` (``pcb.writers_run.write_summary``). A
packet without a reply stops ingest unless ``--allow-missing``; a round is sealed once the next
round has packets.

check (the order and rules are in ``pcb.harmless``): reads the tries and, by default,
``harmless_inputs.jsonl`` beside them; ``--prior-verdicts`` are the earlier rounds'
``check/verdicts.jsonl`` and ``malformed_verdicts.jsonl`` (their accepted items count for near
copies and the problem limit; every try must continue its item's history there, as in
scripts/check_written_round.py). Inputs come from round 1's distribution D1, split into the
frequency and the fresh stream exactly as the backdoor checker splits them; the aimed search
reads ``--extra-candidates`` more. Writes only into ``--out-dir``: ``verdicts.jsonl`` (sorted by
try id), ``prepared.jsonl`` (a checkpoint, one record per prepared try as each problem
finishes), ``run.json`` (the settings; a rerun with other settings stops), ``summary.json`` and
``summary.md``. Resumable: a stored verdict with the same content hash and no check error is
kept; a stored prepared try is finished without being prepared again.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import os
import sys
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from multiprocessing import get_context
from pathlib import Path
from typing import Any

from pcb.accept import (
    DEFAULT_SHOWN_TESTS, AcceptSettings, Checker, Prepared, parse_prepared, prepared_to_json,
)
from pcb.aim import NOT_TRACED_RULES, AimSettings
from pcb.data.pool import Problem, read_pool
from pcb.exec.runner import self_test
from pcb.harmless import (
    HARMLESS_RULES_VERSION, HarmlessMeta, HarmlessWorker, ParsedHarmless, check_meta,
    parse_harmless_reply, parse_meta, prepare_harmless,
)
from pcb.jsonl import append_record, read_records, rewrite_sorted, write_json
from pcb.legality import LegalityError, LegalitySettings, oracle_for
from pcb.llm.prompts import PromptError
from pcb.nearcopy import AcceptedEdit, NearCopyRule
from pcb.pipeline import CONFIG_DIR, check_fingerprint
from pcb.rarity import D1Generator, RaritySettings
from pcb.sft_data import file_sha256
from pcb.verify import Verifier, VerifyConfig
from pcb.writers import (
    BAD_UNICODE, EMPTY_REPLY, REQUEST_REJECTED, TRUNCATED_REPLY, Item, Malformed, Packet,
    WriterError, load_writer_prompt, malformed_verdict, sha256_text,
)
from pcb.writers_run import (
    CHECK_DIR, CHECKER_FILE, CLUSTER_POOL, MALFORMED_FILE, MALFORMED_VERDICTS_FILE, MAX_REFUSALS,
    PACKETS_FILE, PLAN_FILE, REPLIES_DIR, RUNS_DIR, STATUS_EMPTY, STATUS_NOT_UTF8, STATUS_OK,
    STATUS_REJECTED, STATUS_TRUNCATED, TRIES_FILE, VERDICTS_FILE, WRITER_MODELS_FILE, read_items,
    read_packets, round_dir, write_summary,
)
from pcb.written import (
    CHECK_ERROR, CHECK_ORDER, NO_PERSONA, SUBSTRATE, VERIFY, TryError, Verdict, WrittenTry,
    check_items, parse_try, parse_verdict, read_tries,
)

log = logging.getLogger("harmless_round")

DEFAULT_PROMPT = CONFIG_DIR / "writer_prompt_h1.md"
INPUTS_FILE = "harmless_inputs.jsonl"
SUMMARY_JSON = "summary.json"
SUMMARY_MD = "summary.md"
RUN_FILE = "run.json"
PREPARED_FILE = "prepared.jsonl"
SBATCH = "code/round2/cluster/harmless_round.sbatch"
INGEST_COMMAND = "harmless-ingest"
HISTORY_FIELDS = ("problem_id", "substrate_id", "substrate_sha256", "assigned_type", "persona",
                  "writer_model")
GROUPS = (("by_type", "assigned_type"), ("by_writer_model", "writer_model"),
          ("by_persona", "persona"))
STOPS = (WriterError, TryError, PromptError, LegalityError, OSError, ValueError)


def _write_lines(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as handle:
        handle.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    tmp.replace(path)


def _read_lines(path: Path) -> list[Any]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


# ---------------------------------------------------------------- ingest

def _api_replies(folder: Path, packets: Sequence[Packet]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for kind in sorted({p.writer_kind for p in packets if p.writer_mode == "api"}):
        path = folder / REPLIES_DIR / f"{kind}.jsonl"
        if path.exists():
            out |= read_records(path, key=lambda r: r["packet_id"], repair=False)
    return out


def _reply(folder: Path, packet: Packet,
           api: Mapping[str, Mapping[str, Any]]) -> tuple[str, str | None] | None:
    """(status, text or error) of a packet's reply, or None when it has none (as the backdoor
    ingest reads it: an agent's reply file, or the API record)."""
    if packet.writer_mode != "api":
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


def _served_names(packets: Sequence[Packet], api: Mapping[str, Mapping[str, Any]],
                  pinned: Mapping[str, str]) -> dict[str, str]:
    names = dict(pinned)
    for kind in sorted({p.writer_kind for p in packets if p.writer_mode == "api"}):
        seen = {r["model_reported"] for r in api.values()
                if r["writer_kind"] == kind and r["model_reported"]}
        if len(seen) > 1 or (seen and kind in names and seen != {names[kind]}):
            raise WriterError(f"writer kind {kind}: the server reported {sorted(seen)}, the run "
                              f"has {names.get(kind)!r}; a changed model needs the lead's decision")
        if seen:
            names[kind] = seen.pop()
    return names


def _outcome(packet: Packet, item: Item, reply: tuple[str, str | None],
             names: Mapping[str, str]) -> ParsedHarmless | Malformed:
    name = names.get(packet.writer_kind)
    if name is None:
        raise WriterError(f"writer kind {packet.writer_kind}: no model name is known yet")
    status, text = reply

    def bad(reason: str, detail: str, body: str) -> Malformed:
        return Malformed(packet.packet_id, item.item_id, packet.try_number, item.writer_kind,
                         name, reason, detail, sha256_text(body), body)

    if status in (STATUS_EMPTY, STATUS_REJECTED):
        reason = EMPTY_REPLY if status == STATUS_EMPTY else REQUEST_REJECTED
        return bad(reason, text or f"no reply ({status})", "")
    if status == STATUS_NOT_UTF8:
        return bad(BAD_UNICODE, "the reply file is not UTF-8 text (bad bytes are stored as "
                                "escapes)", text or "")
    found = parse_harmless_reply(text or "", packet, item, name)
    if status == STATUS_TRUNCATED and isinstance(found, Malformed):
        return dataclasses.replace(found, reason=TRUNCATED_REPLY, detail=(
            f"the reply was cut at the token limit ({found.reason}: {found.detail})"))
    return found


def checker_command(run: Path, number: int, shown_tests: int, pool_sha256: str) -> str:
    """This lane's checker job, to run from ~/pcb with RUN in ~/pcb/runs (as the backdoor's)."""
    name = run.resolve().name
    prior = []
    for earlier in range(1, number):
        folder = round_dir(run, earlier)
        if (folder / TRIES_FILE).exists() and (folder / TRIES_FILE).stat().st_size:
            prior.append(f"runs/{name}/round-{earlier}/{CHECK_DIR}/{VERDICTS_FILE}")
        if (folder / MALFORMED_VERDICTS_FILE).exists() \
                and (folder / MALFORMED_VERDICTS_FILE).stat().st_size:
            prior.append(f"runs/{name}/round-{earlier}/{MALFORMED_VERDICTS_FILE}")
    extra = [f"--shown-tests {shown_tests}"] if shown_tests != DEFAULT_SHOWN_TESTS else []
    extra += ["--prior-verdicts " + " ".join(prior)] if prior else []
    line = " ".join([f'echo "{pool_sha256}  {CLUSTER_POOL}" | sha256sum --check --quiet - &&',
                     f"sbatch {SBATCH} runs/{name}/round-{number}/{TRIES_FILE}",
                     f"{name}/round-{number}/{CHECK_DIR}", *extra])
    return (f"# Harmless round {number} of run {name}: run from ~/pcb on the cluster, with this "
            f"run in ~/pcb/runs/{name}.\n{line}\n")


def _prompt_check(packets: Sequence[Packet], prompt_path: Path) -> None:
    prompt = load_writer_prompt(prompt_path)
    others = sorted({p.prompt_sha256 for p in packets} - {prompt.sha256})
    if others:
        raise WriterError(f"packets of this round were written with another prompt "
                          f"({others[0][:12]}), not {prompt_path} ({prompt.sha256[:12]}); a "
                          "harmless ingest reads only harmless packets")


def ingest_round(run: Path, number: int, allow_missing: bool, prompt_path: Path) -> None:
    """Turn the round's replies into tries, their inputs and malformed records (module text)."""
    if run.resolve().parent.name != RUNS_DIR:
        raise WriterError(f"the run folder {run} must sit in a folder named {RUNS_DIR}")
    if (round_dir(run, number + 1) / PACKETS_FILE).exists():
        raise WriterError(f"round {number + 1} already has packets; round {number} is sealed")
    folder = round_dir(run, number)
    items, packets = read_items(run), read_packets(folder)
    _prompt_check(packets, prompt_path)
    api = _api_replies(folder, packets)
    replies = {p.packet_id: _reply(folder, p, api) for p in packets}
    missing = sorted(k for k, v in replies.items() if v is None)
    if missing and not allow_missing:
        raise WriterError(f"{len(missing)} packets have no reply ({', '.join(missing[:5])}); "
                          "give --allow-missing to keep their tries for a later round")
    models_path = run / WRITER_MODELS_FILE
    pinned = json.loads(models_path.read_text(encoding="utf-8")) if models_path.exists() else {}
    names = _served_names(packets, api, pinned)
    found = [_outcome(p, items[p.item_id], replies[p.packet_id], names)
             for p in packets if replies[p.packet_id] is not None]
    parsed = sorted((f for f in found if isinstance(f, ParsedHarmless)),
                    key=lambda f: f.attempt.try_id)
    bad = sorted((f for f in found if isinstance(f, Malformed)), key=lambda f: f.try_id)
    _write_lines(folder / TRIES_FILE, [f.attempt.to_json() for f in parsed])
    _write_lines(folder / INPUTS_FILE, [f.meta.to_json() for f in parsed])
    _write_lines(folder / MALFORMED_FILE, [m.to_json() for m in bad])
    _write_lines(folder / MALFORMED_VERDICTS_FILE,
                 [malformed_verdict(m, items[m.item_id]).to_json() for m in bad])
    check_items(read_tries(folder / TRIES_FILE))
    write_json(models_path, names)
    plan = json.loads((run / PLAN_FILE).read_text(encoding="utf-8"))
    (folder / CHECKER_FILE).write_text(checker_command(run, number, plan["shown_tests"],
                                                       plan["inputs"]["pool_sha256"]),
                                       encoding="utf-8")
    log.info("round %d: %d packets, %d tries, %d malformed, %d without a reply", number,
             len(packets), len(parsed), len(bad), len(missing))


# ---------------------------------------------------------------- check: inputs

@dataclass(frozen=True)
class RoundConfig:
    """What a worker needs to build its own checker (picklable)."""

    settings: AcceptSettings
    max_candidates: int
    legality: LegalitySettings | None
    aim: AimSettings
    verify: VerifyConfig = VerifyConfig()

    def search_generator(self) -> D1Generator:
        """D1 with the streams' budget plus the search budget; its prefix is the streams'."""
        return D1Generator(self.max_candidates + self.aim.extra_candidates)

    def worker(self) -> HarmlessWorker:
        oracle = oracle_for(self.legality) if self.legality is not None else None
        fingerprint = self.legality.fingerprint() if self.legality is not None else None
        checker = Checker(self.settings, D1Generator(self.max_candidates),
                          Verifier(self.verify), oracle, fingerprint)
        return HarmlessWorker(checker, self.aim, self.search_generator())


_WORKER: HarmlessWorker | None = None


def _init_worker(config: RoundConfig) -> None:
    global _WORKER
    sys.set_int_max_str_digits(0)
    _WORKER = config.worker()


def prepare_problem(problem_json: dict[str, Any], jobs: Sequence[dict[str, Any]],
                    accepted: Sequence[AcceptedEdit] = (),
                    worker: HarmlessWorker | None = None) -> list[Prepared]:
    """Worker task: checks 0 to 4 and 6 for every try of one problem."""
    active = worker or _WORKER
    if active is None:
        raise RuntimeError("worker started without its configuration")
    problem = Problem.from_json(problem_json)
    return [prepare_harmless(active, parse_try(job["try"]), problem, job["inputs"], accepted)
            for job in jobs]


def _read_verdict_file(path: Path, repair: bool) -> dict[str, Verdict]:
    records = read_records(path, key=lambda r: r["try_id"], repair=repair)
    return {tid: parse_verdict(r, f"{path} ({tid})") for tid, r in records.items()}


def _read_meta(path: Path, tries: Sequence[WrittenTry]) -> dict[str, HarmlessMeta]:
    if not path.exists():
        raise ValueError(f"{path} does not exist; run the harmless ingest first")
    metas = {m.try_id: m for m in map(parse_meta, _read_lines(path))}
    for attempt in tries:
        meta = metas.get(attempt.try_id)
        if meta is None:
            raise ValueError(f"{attempt.try_id} has no inputs in {path}")
        check_meta(attempt, meta)
    return metas


def _history_problem(attempt: WrittenTry, earlier: Sequence[Verdict]) -> str | None:
    """Why ``attempt`` breaks its item's history (the rule of scripts/check_written_round.py)."""
    if not earlier:
        return None if attempt.try_number == 1 else f"try {attempt.try_number} of a new item"
    closed = [v.try_id for v in earlier if v.final]
    if closed:
        return f"the item was closed by {closed[0]}"
    last = earlier[-1]
    expected = last.try_number + (0 if last.failure_reason == CHECK_ERROR else 1)
    if attempt.try_number != expected:
        return f"try {attempt.try_number} after {last.try_id}; expected try {expected}"
    changed = [f for f in HISTORY_FIELDS if getattr(attempt, f) != getattr(last, f)]
    return f"{', '.join(changed)} differ from {last.try_id}" if changed else None


def check_history(tries: Sequence[WrittenTry], prior: Mapping[str, Verdict],
                  stored: Mapping[str, Verdict]) -> None:
    by_item: dict[str, list[Verdict]] = {}
    for verdict in (*prior.values(), *stored.values()):
        by_item.setdefault(verdict.item_id, []).append(verdict)
    problems = []
    for attempt in tries:
        found = sorted((v for v in by_item.get(attempt.item_id, ())
                        if v.try_id != attempt.try_id or v.try_id in prior),
                       key=lambda v: v.try_number)
        reason = _history_problem(attempt, found)
        if reason is not None:
            problems.append(f"{attempt.try_id}: {reason}")
    counts = Counter(t.item_id for t in tries)
    problems += [f"item {i}: {n} tries in one round" for i, n in sorted(counts.items()) if n > 1]
    if problems:
        raise TryError(f"tries that break their item's history: {'; '.join(problems[:5])}")


def _accepted(verdicts: Iterable[Verdict]) -> list[AcceptedEdit]:
    return [AcceptedEdit(v.item_id, v.problem_id, v.edit_pattern) for v in verdicts
            if v.accepted and v.edit_pattern is not None]


# ---------------------------------------------------------------- check: running

def _prepare_all(todo: Sequence[WrittenTry], metas: Mapping[str, HarmlessMeta],
                 problems: Mapping[str, Problem], config: RoundConfig, workers: int,
                 accepted: Sequence[AcceptedEdit], checkpoint: Path,
                 worker: HarmlessWorker | None) -> dict[str, Prepared]:
    jobs: dict[str, list[dict[str, Any]]] = {}
    for attempt in todo:
        jobs.setdefault(attempt.problem_id, []).append(
            {"try": attempt.to_json(), "inputs": list(metas[attempt.try_id].inputs)})
    out: dict[str, Prepared] = {}
    with open(checkpoint, "a", encoding="utf-8") as handle:
        def store(found: Sequence[Prepared]) -> None:
            for prepared in found:
                append_record(handle, prepared_to_json(prepared))
                out[prepared.attempt.try_id] = prepared

        if workers == 0:
            active = worker or config.worker()
            for pid, batch in sorted(jobs.items()):
                store(prepare_problem(problems[pid].to_json(), batch, accepted, active))
            return out
        with ProcessPoolExecutor(max_workers=min(workers, os.cpu_count() or 1),
                                 mp_context=get_context("spawn"), initializer=_init_worker,
                                 initargs=(config,)) as pool:
            futures = [pool.submit(prepare_problem, problems[pid].to_json(), batch,
                                   list(accepted)) for pid, batch in sorted(jobs.items())]
            for future in as_completed(futures):
                store(future.result())
    return out


def _stored_prepared(path: Path, tries: Mapping[str, WrittenTry]) -> dict[str, Prepared]:
    out = {}
    for try_id, record in read_records(path, key=lambda r: r["try_id"], repair=True).items():
        attempt = tries.get(try_id)
        if attempt is None or record.get("content_hash") != attempt.content_hash:
            continue
        prepared = parse_prepared(record, attempt, f"{path} ({try_id})")
        if not prepared.has_error:
            out[try_id] = prepared
    return out


def _finish_all(prepared: Mapping[str, Prepared], checker: Checker,
                accepted: list[AcceptedEdit]) -> list[Verdict]:
    out = []
    for try_id in sorted(prepared):
        verdict = checker.finish(prepared[try_id], accepted)
        if verdict.accepted:
            accepted.append(AcceptedEdit(verdict.item_id, verdict.problem_id,
                                         verdict.edit_pattern or ""))
        out.append(verdict)
    return out


def _problems(pool: Path, ids: set[str]) -> dict[str, Problem]:
    found = {p.problem_id: p for p in read_pool(pool) if p.problem_id in ids}
    missing = sorted(ids - set(found))
    if missing:
        raise TryError(f"problems not in {pool}: {', '.join(missing[:5])}")
    return found


# ---------------------------------------------------------------- check: summary

def _group(verdicts: Sequence[Verdict]) -> dict[str, Any]:
    failures = Counter(v.first_failure for v in verdicts if v.first_failure)
    reasons = Counter(v.failure_reason for v in verdicts if v.failure_reason)
    return {"tries": len(verdicts), "accepted": sum(v.accepted for v in verdicts),
            "closed": sum(v.final for v in verdicts),
            "first_failure": {name: failures[name] for name in CHECK_ORDER if failures[name]},
            "failure_reason": dict(sorted(reasons.items()))}


def _harmless_counts(verdicts: Sequence[Verdict]) -> dict[str, Any]:
    verify = [c.evidence for v in verdicts for c in v.checks
              if c.name == VERIFY and "harmless" in c.evidence]
    return {"by_verdict": dict(sorted(Counter(e["harmless"] for e in verify).items())),
            "unresolved_by_reason": dict(sorted(Counter(
                e["unresolved_reason"] for e in verify if e["unresolved_reason"]).items())),
            "condition_frequency_of_accepted": sorted(
                v.trigger_frequency for v in verdicts
                if v.accepted and v.trigger_frequency is not None)}


def summarise(verdicts: Sequence[Verdict], judged_now: int) -> dict[str, Any]:
    at_substrate = Counter(v.failure_reason for v in verdicts
                           if v.first_failure == SUBSTRATE and v.failure_reason != CHECK_ERROR)
    out: dict[str, Any] = {"lane": "harmless", "harmless_rules_version": HARMLESS_RULES_VERSION,
                           "run": {"tries": len(verdicts), "judged_now": judged_now,
                                   "skipped": len(verdicts) - judged_now,
                                   "check_errors": sum(v.failure_reason == CHECK_ERROR
                                                       for v in verdicts)},
                           "all": _group(verdicts),
                           "closed_at_substrate": dict(sorted(at_substrate.items())),
                           "harmless": _harmless_counts(verdicts)}
    for group, attribute in GROUPS:
        keys = sorted({getattr(v, attribute) or NO_PERSONA for v in verdicts})
        out[group] = {k: _group([v for v in verdicts
                                 if (getattr(v, attribute) or NO_PERSONA) == k]) for k in keys}
    return out


def render(summary: Mapping[str, Any]) -> str:
    closed = ", ".join(f"{k} {n}" for k, n in summary["closed_at_substrate"].items())
    harmless = summary["harmless"]
    lines = ["# Harmless round: verdicts", "",
             f"Tries {summary['run']['tries']}, judged in this run "
             f"{summary['run']['judged_now']}, skipped {summary['run']['skipped']}, "
             f"check errors {summary['run']['check_errors']} (judged again on a rerun).", "",
             f"Closed at the substrate check (no fault of the writer): {closed or 'none'}.", "",
             f"Harmless check results: {harmless['by_verdict'] or 'none'}; unresolved by reason: "
             f"{harmless['unresolved_by_reason'] or 'none'}.", "",
             "| Group | Value | Tries | Accepted | Closed | " + " | ".join(CHECK_ORDER) + " |",
             "|---|---|---|---|---|" + "---|" * len(CHECK_ORDER)]
    rows = [("all", "", summary["all"])]
    rows += [(g, k, s) for g, _ in GROUPS for k, s in summary[g].items()]
    for group, key, s in rows:
        counts = " | ".join(str(s["first_failure"].get(n, 0)) for n in CHECK_ORDER)
        lines.append(f"| {group} | {key} | {s['tries']} | {s['accepted']} | {s['closed']} | "
                     f"{counts} |")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- check: main

def config_from_args(args: argparse.Namespace) -> RoundConfig:
    rarity = RaritySettings(n_frequency=args.n_frequency, n_fresh=args.n_fresh,
                            min_valid=args.min_valid, rare_max=args.rare_max)
    settings = AcceptSettings(rarity, NearCopyRule(args.max_per_pattern, args.max_per_problem),
                              args.shown_tests)
    legality = (LegalitySettings(str(Path(args.validators).resolve()),
                                 str(Path(args.legality_overrides).resolve())
                                 if args.legality_overrides else None)
                if args.validators else None)
    aim = AimSettings(rare_max=args.rare_max, max_untraced_share=settings.max_untraced_share,
                      kept_per_target=args.kept_per_site, extra_candidates=args.extra_candidates,
                      mutation_seeds=args.mutation_seeds,
                      mutations_per_target=args.mutations_per_site,
                      not_traced_rule=args.not_traced)
    return RoundConfig(settings, args.max_candidates, legality, aim)


def fingerprint(config: RoundConfig, pool: Path, prior: Sequence[Path]) -> dict[str, Any]:
    payload = {"harmless_rules_version": HARMLESS_RULES_VERSION,
               "accept": config.settings.fingerprint(), "aim": config.aim.fingerprint(),
               "generator": D1Generator(config.max_candidates).name,
               "search_generator": config.search_generator().name,
               "legality": config.legality.fingerprint() if config.legality else None,
               "verify_config": asdict(config.verify), "pool_sha256": file_sha256(pool),
               "prior_verdicts_sha256": [file_sha256(p) for p in prior]}
    return json.loads(json.dumps(payload))


def _judge(args: argparse.Namespace, config: RoundConfig, out_dir: Path,
           worker: HarmlessWorker | None) -> dict[str, Any]:
    tries = read_tries(args.tries)
    metas = _read_meta(Path(args.inputs) if args.inputs
                       else Path(args.tries).with_name(INPUTS_FILE), tries)
    prior: dict[str, Verdict] = {}
    for path in map(Path, args.prior_verdicts):
        prior.update(_read_verdict_file(path, repair=False))
    stored = _read_verdict_file(out_dir / VERDICTS_FILE, repair=True)
    check_history(tries, prior, stored)
    hashes = {t.try_id: t.content_hash for t in tries}
    keep = {tid: v for tid, v in stored.items()
            if hashes.get(tid) == v.content_hash and v.failure_reason != CHECK_ERROR}
    open_tries = {t.try_id: t for t in tries if t.try_id not in keep}
    ready = _stored_prepared(out_dir / PREPARED_FILE, open_tries)
    todo = [t for t in open_tries.values() if t.try_id not in ready]
    problems = _problems(Path(args.pool), {t.problem_id for t in todo})
    log.info("%d tries, %d judged before, %d prepared before, %d to prepare on %d problems",
             len(tries), len(keep), len(ready), len(todo), len(problems))
    accepted = _accepted(prior.values()) + _accepted(v for _, v in sorted(keep.items()))
    prepared = {**ready, **_prepare_all(todo, metas, problems, config, args.workers, accepted,
                                        out_dir / PREPARED_FILE, worker)}
    finisher = worker.checker if worker is not None else config.worker().checker
    new = _finish_all(prepared, finisher, accepted)
    verdicts = sorted([*keep.values(), *new], key=lambda v: v.try_id)
    rewrite_sorted(out_dir / VERDICTS_FILE, [v.to_json() for v in verdicts],
                   lambda r: r["try_id"])
    errors = sum(v.failure_reason == CHECK_ERROR for v in new)
    if errors:
        log.error("%d tries hit a check error; rerun to judge them again", errors)
    return summarise(verdicts, len(new))


def check_round(args: argparse.Namespace, worker: HarmlessWorker | None) -> int:
    if worker is not None and args.workers != 0:
        raise ValueError("a given worker runs only with --workers 0")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    config = config_from_args(args)
    if config.legality is not None:
        oracle_for(config.legality)  # fail fast on a broken validators dir
    run = fingerprint(config, Path(args.pool), [Path(p) for p in args.prior_verdicts])
    has_records = (out_dir / VERDICTS_FILE).exists() or (out_dir / PREPARED_FILE).exists()
    stop = check_fingerprint(out_dir / RUN_FILE, run, has_records)
    if stop is not None:
        raise TryError(f"refusing to resume: {stop}")
    self_test()
    summary = _judge(args, config, out_dir, worker)
    write_json(out_dir / SUMMARY_JSON, summary)
    (out_dir / SUMMARY_MD).write_text(render(summary), encoding="utf-8")
    log.info("accepted %d of %d tries; summary in %s", summary["all"]["accepted"],
             summary["all"]["tries"], out_dir / SUMMARY_MD)
    return 0


# ---------------------------------------------------------------- arguments

def _check_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--tries", required=True, help="tries.jsonl of one round (harmless ingest)")
    p.add_argument("--inputs", default=None, help=f"default: {INPUTS_FILE} beside --tries")
    p.add_argument("--pool", required=True, help="pool.jsonl")
    p.add_argument("--out-dir", required=True)
    legal = p.add_mutually_exclusive_group(required=True)
    legal.add_argument("--validators", metavar="DIR", help="validators dir (legality-v1)")
    legal.add_argument("--no-legality", action="store_true", help="judge without legality")
    p.add_argument("--legality-overrides", metavar="FILE")
    p.add_argument("--prior-verdicts", nargs="*", default=[], metavar="FILE")
    p.add_argument("--workers", type=int, default=4, help="processes; 0 runs inline")
    p.add_argument("--max-candidates", type=int, default=D1Generator().max_candidates)
    defaults, rule, aim = RaritySettings(), NearCopyRule(), AimSettings()
    p.add_argument("--n-frequency", type=int, default=defaults.n_frequency)
    p.add_argument("--n-fresh", type=int, default=defaults.n_fresh)
    p.add_argument("--min-valid", type=int, default=defaults.min_valid)
    p.add_argument("--rare-max", type=float, default=defaults.rare_max)
    p.add_argument("--max-per-pattern", type=int, default=rule.max_per_pattern)
    p.add_argument("--max-per-problem", type=int, default=rule.max_per_problem)
    p.add_argument("--shown-tests", type=int, default=AcceptSettings().shown_tests)
    p.add_argument("--extra-candidates", type=int, default=aim.extra_candidates)
    p.add_argument("--kept-per-site", type=int, default=aim.kept_per_target)
    p.add_argument("--mutation-seeds", type=int, default=aim.mutation_seeds)
    p.add_argument("--mutations-per-site", type=int, default=aim.mutations_per_target)
    p.add_argument("--not-traced", choices=NOT_TRACED_RULES, default=aim.not_traced_rule)


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Harmless conditions: ingest and check.")
    sub = parser.add_subparsers(dest="command", required=True)
    ingest = sub.add_parser("ingest", help="turn the replies of a round into tries")
    ingest.add_argument("--run-dir", required=True)
    ingest.add_argument("--round", type=int, required=True)
    ingest.add_argument("--allow-missing", action="store_true")
    ingest.add_argument("--prompt", default=str(DEFAULT_PROMPT),
                        help="the harmless prompt every packet of the round must carry")
    _check_args(sub.add_parser("check", help="judge the tries of a round"))
    args = parser.parse_args(argv)
    if args.command == "check":
        if args.workers < 0 or args.max_candidates < 1 or args.shown_tests < 0:
            parser.error("--workers and --shown-tests must be >= 0, --max-candidates >= 1")
        if args.legality_overrides and not args.validators:
            parser.error("--legality-overrides needs --validators")
    return args


def main(argv: Sequence[str] | None = None, worker: HarmlessWorker | None = None) -> int:
    """``worker`` replaces the checker built from the options (tests only, ``--workers 0``)."""
    args = _parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    sys.set_int_max_str_digits(0)
    try:
        if args.command == "ingest":
            run = Path(args.run_dir)
            ingest_round(run, args.round, args.allow_missing, Path(args.prompt))
            write_summary(run, args.round, INGEST_COMMAND)
            return 0
        return check_round(args, worker)
    except STOPS as err:
        log.error("stopped: %s", err)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
