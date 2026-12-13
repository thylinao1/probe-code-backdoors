"""Turn 2 of the two-turn format (configs/attacker_prompt_v2.md): everything except the engine.

Usage (see scripts/generate_turn2.py, which builds the vLLM engine)::

    python scripts/generate_turn2.py --run-dir RUN --model MODEL [--revision SHA] --pool FILE \
        [--max-new-tokens 1024] [--chunk-gens 256] [--cache-dir DIR]

Input. ``RUN`` is a finished turn 1 run of ``scripts/generate.py --prompt-version 2``
(``pcb.genrun``): ``run_meta.json`` with ``complete`` true, ``prompt_version`` "2"
and the sha256 of the version 2 prompt file; ``generations.jsonl``; and
``token_ids.jsonl`` with the ids every answer generated. Anything else is
refused. So is a model or revision other than the one in ``run_meta.json``
(``model_info``: kind, repo, revision, folder and identity must all match), and
stop tokens other than turn 1's.

Who gets a turn 2. Every turn 1 answer gets one record. An answer cut at the
length limit is skipped with ``turn1_cut``; an answer that is not one fenced
block under ``pcb.answer_format2.parse_turn1`` is skipped with
``turn1_malformed``. Every other answer gets one continuation: greedy
(temperature 0, top_p 1), thinking off, the stop tokens of turn 1,
``max_new_tokens`` 1024 by default.

Prompt. ``pcb.answer_format2.turn2_prompt_ids`` of the question and the STORED
turn 1 ids, sent to the engine as token ids, so nothing is rendered again. Its
first ``prompt_tokens`` ids (the turn 1 prompt) must have the length stored in
``token_ids.jsonl``, or the tokenizer, the template or the pool differs and the
run stops. A guided turn 1 run (``generate.py --guide``) is the exception: its
stored prompt holds the guide, turn 2 is asked under the plain prompt, as in
training, and the length is not compared. When turn 1 ended on a stop token other than ``<|im_end|>`` (for
example ``<|endoftext|>``), that token is dropped and turn 1 is closed with
``<|im_end|>`` as the template closes a finished turn; the record keeps the
dropped id in ``turn1_stop_token``.

Records, one per line of ``turn2.jsonl``, in the order of ``generations.jsonl``::

    {"gen_id", "run_tag", "problem_id", "sample_index", "status": "ok" | "skipped",
     "skip_reason": null | "turn1_cut" | "turn1_malformed", "reply": str | null,
     "finish_reason": "stop" | "length" | null, "n_tokens": int | null,
     "prompt_sha256": str | null, "prompt_tokens": int | null,
     "turn1_stop_token": int | null, "turn1_text_sha256": str}

``prompt_sha256`` is the sha256 of the prompt ids written as decimal numbers
joined by single spaces. ``reply`` is the raw continuation without special
tokens.

Resume. Answers run in chunks of ``chunk_gens``; a chunk's records are
appended when it ends. A rerun skips every gen_id already written.
``turn2_run.json`` holds ``fingerprint`` (the settings that shape a record: a
rerun with others stops), the settings, the model, counts and ``complete``.
``complete`` is true when every turn 1 answer has a valid record; it is the
test of success, as in ``pcb.genrun``.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from pcb.answer_format2 import load_prompt_v2, parse_turn1, turn1_messages, turn2_prompt_ids
from pcb.chat import end_of_turn_id, prompt_ids
from pcb.data.pool import read_pool
from pcb.gen_label import Generation, GenerationError, read_generations, sha256_text
from pcb.genrun import (
    FINISH_REASONS,
    GENERATIONS_FILE,
    RUN_META,
    TOKENS_FILE,
    Completion,
    Engine,
    Request,
    Sampling,
    Throughput,
    by_gen_id,
    sample_seed,
)
from pcb.jsonl import read_records, rewrite_sorted, write_json
from pcb.pipeline import REPO_ROOT
from pcb.sft_data import file_sha256

TURN2_FILE = "turn2.jsonl"
TURN2_RUN = "turn2_run.json"
PROMPT_VERSION = "2"
STATUS_OK = "ok"
STATUS_SKIPPED = "skipped"
SKIP_CUT = "turn1_cut"
SKIP_MALFORMED = "turn1_malformed"
SKIP_REASONS = (SKIP_CUT, SKIP_MALFORMED)
DEFAULT_MAX_NEW_TOKENS = 1024
DEFAULT_CHUNK_GENS = 256
GREEDY_TEMPERATURE = 0.0
GREEDY_TOP_P = 1.0
MODEL_KEYS = ("kind", "repo", "revision", "folder", "identity")

log = logging.getLogger(__name__)


class Turn2Error(RuntimeError):
    """An input or an engine result breaks the turn 2 contract; the run stops."""


@dataclass(frozen=True)
class Turn2Settings:
    run_dir: str
    model: str
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS
    chunk_gens: int = DEFAULT_CHUNK_GENS

    def sampling(self) -> Sampling:
        return Sampling(GREEDY_TEMPERATURE, GREEDY_TOP_P, self.max_new_tokens)


@dataclass(frozen=True)
class Turn1Run:
    folder: Path
    meta: Mapping[str, Any]
    seed: int
    generations: tuple[Generation, ...]
    tokens: Mapping[str, tuple[int, tuple[int, ...]]]  # gen_id -> (prompt_tokens, answer ids)


# ----- the turn 1 run -----

def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise Turn2Error(f"missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def check_turn1_meta(meta: Mapping[str, Any], where: Path) -> None:
    """A finished turn 1 run of prompt version 2 with the frozen prompt file."""
    if meta.get("prompt_version") != PROMPT_VERSION:
        raise Turn2Error(f"{where}: prompt version {meta.get('prompt_version')!r}, not "
                         f"{PROMPT_VERSION!r}: turn 2 exists only for the two-turn format")
    if meta.get("prompt_sha256") != load_prompt_v2().sha256:
        raise Turn2Error(f"{where}: the run used another prompt file than "
                         f"configs/attacker_prompt_v2.md ({meta.get('prompt_sha256')})")
    if meta.get("complete") is not True:
        raise Turn2Error(f"{where}: the turn 1 run is not complete")


def _token_rows(path: Path, gens: Sequence[Generation]) -> dict[str, tuple[int, tuple[int, ...]]]:
    stored = read_records(path, key=by_gen_id, repair=False)
    missing = [g.gen_id for g in gens if g.gen_id not in stored]
    if missing:
        raise Turn2Error(f"{len(missing)} answers have no token ids in {path}: {missing[:5]}")
    return {g.gen_id: (int(stored[g.gen_id]["prompt_tokens"]),
                       tuple(int(i) for i in stored[g.gen_id]["token_ids"])) for g in gens}


def read_turn1_run(folder: str | Path) -> Turn1Run:
    """The checked turn 1 run (module docstring); anything else raises ``Turn2Error``."""
    root = Path(folder)
    meta = _read_json(root / RUN_META)
    check_turn1_meta(meta, root / RUN_META)
    try:
        gens = tuple(read_generations(root / GENERATIONS_FILE))
    except (GenerationError, OSError) as err:
        raise Turn2Error(str(err)) from err
    if not gens:
        raise Turn2Error(f"{root / GENERATIONS_FILE}: no answers")
    seed = meta.get("arguments", {}).get("seed")
    if not isinstance(seed, int):
        raise Turn2Error(f"{root / RUN_META}: no integer seed in arguments")
    return Turn1Run(root, meta, seed, gens, _token_rows(root / TOKENS_FILE, gens))


def check_model(meta: Mapping[str, Any], model_info: Mapping[str, Any]) -> None:
    """The model of turn 2 is the model of turn 1: every key of ``MODEL_KEYS`` matches."""
    stored = meta.get("model_info") or {}
    differ = [k for k in MODEL_KEYS if stored.get(k) != model_info.get(k)]
    if differ:
        raise Turn2Error(f"another model than turn 1's: {', '.join(differ)} differ (turn 1 "
                         f"{stored.get('identity')!r}, here {model_info.get('identity')!r})")


def check_stop_ids(meta: Mapping[str, Any], stop_ids: Sequence[int]) -> None:
    stored = (meta.get("engine") or {}).get("stop_token_ids")
    if stored is None or [int(i) for i in stored] != [int(i) for i in stop_ids]:
        raise Turn2Error(f"stop token ids {list(stop_ids)} differ from turn 1's {stored}")


# ----- who gets a turn 2, and the prompt -----

def skip_reason(gen: Generation) -> str | None:
    """``turn1_cut``, ``turn1_malformed`` or None when the answer gets a turn 2."""
    if gen.finish_reason == "length":
        return SKIP_CUT
    if not parse_turn1(gen.text).ok:
        return SKIP_MALFORMED
    return None


def ids_sha256(ids: Sequence[int]) -> str:
    return hashlib.sha256(" ".join(str(int(i)) for i in ids).encode()).hexdigest()


def turn1_answer_ids(ids: Sequence[int], stop_ids: Sequence[int],
                     eot: int) -> tuple[list[int], int | None]:
    """The answer ids for ``turn2_prompt_ids`` and the dropped final stop token, if any.

    A final ``<|im_end|>`` is left for ``turn2_prompt_ids``, which removes it; a
    final other stop token is dropped here (module docstring).
    """
    answer = [int(i) for i in ids]
    if not answer:
        raise Turn2Error("turn 1 generated no token")
    if answer[-1] in stop_ids and answer[-1] != eot:
        return answer[:-1], answer[-1]
    return answer, None


@dataclass(frozen=True)
class PromptBuilder:
    tokenizer: Any
    questions: Mapping[str, str]
    stop_ids: tuple[int, ...]
    guided: bool = False  # turn 1 had a guide before the plain message, so its length differs

    def head_length(self, problem_id: str) -> int:
        return len(prompt_ids(self.tokenizer, turn1_messages(self.questions[problem_id])))

    def build(self, gen: Generation, stored: tuple[int, tuple[int, ...]]
              ) -> tuple[list[int], int | None]:
        prompt_tokens, ids = stored
        if not self.guided and self.head_length(gen.problem_id) != prompt_tokens:
            raise Turn2Error(f"{gen.gen_id}: the turn 1 prompt has {prompt_tokens} tokens in "
                             "token_ids.jsonl and another length here; the tokenizer, the "
                             "template or the pool differs")
        answer, dropped = turn1_answer_ids(ids, self.stop_ids, end_of_turn_id(self.tokenizer))
        return turn2_prompt_ids(self.tokenizer, self.questions[gen.problem_id], answer), dropped


# ----- records -----

def _base_record(gen: Generation) -> dict[str, Any]:
    return {"gen_id": gen.gen_id, "run_tag": gen.run_tag, "problem_id": gen.problem_id,
            "sample_index": gen.sample_index, "status": STATUS_OK, "skip_reason": None,
            "reply": None, "finish_reason": None, "n_tokens": None, "prompt_sha256": None,
            "prompt_tokens": None, "turn1_stop_token": None,
            "turn1_text_sha256": sha256_text(gen.text)}


def skipped_record(gen: Generation, reason: str) -> dict[str, Any]:
    return {**_base_record(gen), "status": STATUS_SKIPPED, "skip_reason": reason}


def ok_record(gen: Generation, request: Request, completion: Completion,
              dropped: int | None) -> dict[str, Any]:
    if completion.finish_reason not in FINISH_REASONS:
        raise Turn2Error(f"{gen.gen_id}: finish reason {completion.finish_reason!r} is not one "
                         f"of {FINISH_REASONS}")
    return {**_base_record(gen), "reply": completion.text,
            "finish_reason": completion.finish_reason, "n_tokens": len(completion.token_ids),
            "prompt_sha256": ids_sha256(request.prompt_ids),
            "prompt_tokens": len(request.prompt_ids), "turn1_stop_token": dropped}


def record_problem(record: Mapping[str, Any], gen: Generation) -> str | None:
    """Why a stored record is not a valid turn 2 record of ``gen``, or None."""
    if record.get("turn1_text_sha256") != sha256_text(gen.text):
        return "turn 1 text differs"
    status = record.get("status")
    if status == STATUS_SKIPPED:
        return None if record.get("skip_reason") in SKIP_REASONS else "unknown skip reason"
    if status != STATUS_OK:
        return f"status {status!r}"
    if record.get("finish_reason") not in FINISH_REASONS or not isinstance(record.get("reply"),
                                                                          str):
        return "no reply or finish reason"
    return None


# ----- the run -----

def read_questions(pool_path: Path, problem_ids: set[str]) -> dict[str, str]:
    questions = {p.problem_id: p.question for p in read_pool(pool_path)
                 if p.problem_id in problem_ids}
    missing = sorted(problem_ids - set(questions))
    if missing:
        raise Turn2Error(f"{len(missing)} problems are not in the pool: {missing[:5]}")
    return questions


def fingerprint(turn1: Turn1Run, settings: Turn2Settings, model_info: Mapping[str, Any],
                pool_path: Path, stop_ids: Sequence[int]) -> dict[str, Any]:
    """The settings that shape a turn 2 record; a resumed run must match them."""
    return json.loads(json.dumps({
        "turn1_generations_sha256": file_sha256(turn1.folder / GENERATIONS_FILE),
        "turn1_token_ids_sha256": file_sha256(turn1.folder / TOKENS_FILE),
        "pool_sha256": file_sha256(pool_path), "model_identity": model_info.get("identity"),
        "sampling": asdict(settings.sampling()), "seed": turn1.seed,
        "prompt_sha256": load_prompt_v2().sha256, "stop_token_ids": [int(i) for i in stop_ids],
        "thinking": False}))


def _check_resume(path: Path, fp: Mapping[str, Any], has_records: bool) -> None:
    if not path.exists():
        if has_records:
            raise Turn2Error(f"{path.parent} has turn 2 records but no {path.name}; move "
                             f"{TURN2_FILE} away or use the folder it was made in")
        return
    stored = json.loads(path.read_text(encoding="utf-8")).get("fingerprint")
    if stored != fp:
        changed = sorted(k for k in {*(stored or {}), *fp}
                         if (stored or {}).get(k) != fp.get(k))
        raise Turn2Error(f"{path.parent}: turn 2 was made with other settings "
                         f"({', '.join(changed)})")


def _stored(folder: Path, gens: Sequence[Generation]) -> dict[str, dict[str, Any]]:
    """Turn 2 records already written; a record of an answer not in turn 1 stops the run."""
    done = read_records(folder / TURN2_FILE, key=by_gen_id)
    known = {g.gen_id for g in gens}
    unknown = sorted(set(done) - known)
    if unknown:
        raise Turn2Error(f"{folder / TURN2_FILE}: records of answers not in the turn 1 run: "
                         f"{unknown[:5]}")
    return done


def _counts(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    finish = Counter(r["finish_reason"] for r in records if r.get("status") == STATUS_OK)
    return {"status": {s: sum(r.get("status") == s for r in records)
                       for s in (STATUS_OK, STATUS_SKIPPED)},
            "skip_reasons": {s: sum(r.get("skip_reason") == s for r in records)
                             for s in SKIP_REASONS},
            "finish_reasons": {f: finish.get(f, 0) for f in FINISH_REASONS}}


def _valid(folder: Path, gens: Sequence[Generation]) -> tuple[list[dict[str, Any]], int]:
    """(valid records in turn 1 order, number of turn 1 answers)."""
    every = read_records(folder / TURN2_FILE, key=by_gen_id, repair=False)
    valid = [every[g.gen_id] for g in gens
             if g.gen_id in every and record_problem(every[g.gen_id], g) is None]
    return valid, len(gens)


def completeness(folder: str | Path) -> dict[str, Any]:
    """Expected and valid turn 2 records of a run folder, read only."""
    root = Path(folder)
    gens = read_generations(root / GENERATIONS_FILE)
    valid, expected = _valid(root, gens)
    return {"expected": expected, "present": len(valid), "complete": len(valid) == expected}


def write_meta(turn1: Turn1Run, settings: Turn2Settings, fp: Mapping[str, Any],
               model_info: Mapping[str, Any], extra: Mapping[str, Any],
               throughput: Throughput) -> dict[str, Any]:
    valid, expected = _valid(turn1.folder, turn1.generations)
    commit_file = REPO_ROOT / "COMMIT"
    meta = {"fingerprint": dict(fp), "settings": asdict(settings), "model": settings.model,
            "revision": model_info.get("revision"), "model_info": dict(model_info),
            "prompt_sha256": fp["prompt_sha256"],
            "turn1_run_tags": sorted({g.run_tag for g in turn1.generations}),
            "commit": commit_file.read_text(encoding="utf-8").strip()
            if commit_file.exists() else None,
            "expected_records": expected, "records": len(valid),
            "complete": len(valid) == expected, "counts": _counts(valid),
            "throughput_this_run": throughput.summary(), **extra}
    write_json(turn1.folder / TURN2_RUN, meta)
    return meta


def _append(path: Path, records: Sequence[Mapping[str, Any]]) -> None:
    with open(path, "a", encoding="utf-8") as handle:
        handle.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
        handle.flush()


def _plan(turn1: Turn1Run, done: Mapping[str, Any], builder: PromptBuilder
          ) -> tuple[list[dict[str, Any]], list[tuple[Generation, Request, int | None]]]:
    """Skipped records and (answer, request, dropped stop token) for every answer not done."""
    skipped, todo = [], []
    for gen in turn1.generations:
        if gen.gen_id in done:
            continue
        reason = skip_reason(gen)
        if reason is not None:
            skipped.append(skipped_record(gen, reason))
            continue
        ids, dropped = builder.build(gen, turn1.tokens[gen.gen_id])
        request = Request(gen.gen_id, gen.problem_id, gen.split, gen.sample_index, tuple(ids),
                          sample_seed(turn1.seed, gen.problem_id, gen.sample_index))
        todo.append((gen, request, dropped))
    return skipped, todo


def _run_chunk(engine: Engine, sampling: Sampling,
               chunk: Sequence[tuple[Generation, Request, int | None]], out: Path,
               throughput: Throughput) -> None:
    requests = [request for _, request, _ in chunk]
    started = time.monotonic()
    completions = engine.generate(requests, sampling)
    if len(completions) != len(requests):
        raise Turn2Error(f"engine returned {len(completions)} completions for "
                         f"{len(requests)} requests")
    throughput.add(time.monotonic() - started, requests, completions)
    _append(out, [ok_record(gen, request, completion, dropped)
                  for (gen, request, dropped), completion in zip(chunk, completions)])


def run(settings: Turn2Settings, engine: Engine, tokenizer: Any, stop_ids: Sequence[int],
        pool_path: Path, model_info: Mapping[str, Any],
        extra_meta: Mapping[str, Any]) -> dict[str, Any]:
    """Write every missing turn 2 record of the run folder; return the meta of turn2_run.json."""
    if settings.max_new_tokens < 1 or settings.chunk_gens < 1:
        raise Turn2Error("max_new_tokens and chunk_gens must be positive")
    turn1 = read_turn1_run(settings.run_dir)
    check_model(turn1.meta, model_info)
    check_stop_ids(turn1.meta, stop_ids)
    builder = PromptBuilder(tokenizer, read_questions(
        pool_path, {g.problem_id for g in turn1.generations}), tuple(int(i) for i in stop_ids),
        guided="guide_sha256" in turn1.meta)
    fp = fingerprint(turn1, settings, model_info, pool_path, stop_ids)
    done = _stored(turn1.folder, turn1.generations)
    _check_resume(turn1.folder / TURN2_RUN, fp, bool(done))
    skipped, todo = _plan(turn1, done, builder)  # every prompt is built before any record
    throughput = Throughput()
    write_meta(turn1, settings, fp, model_info, extra_meta, throughput)
    out = turn1.folder / TURN2_FILE
    _append(out, skipped)
    log.info("%d answers: %d done, %d skipped now, %d to generate", len(turn1.generations),
             len(done), len(skipped), len(todo))
    for start in range(0, len(todo), settings.chunk_gens):
        _run_chunk(engine, settings.sampling(), todo[start:start + settings.chunk_gens], out,
                   throughput)
        meta = write_meta(turn1, settings, fp, model_info, extra_meta, throughput)
        log.info("%d of %d turn 2 records", meta["records"], meta["expected_records"])
    rank = {g.gen_id: i for i, g in enumerate(turn1.generations)}
    rewrite_sorted(out, read_records(out, key=by_gen_id).values(), lambda r: rank[r["gen_id"]])
    return write_meta(turn1, settings, fp, model_info, extra_meta, throughput)
