"""Dataset backdoors and their repaired twins, written as a generation run.

Usage (see scripts/dataset_items_as_run.py)::

    python scripts/dataset_items_as_run.py --twins RUN/items.jsonl --pool POOL \
        --run-tag dsrun-1 --out-dir RUNS/dsrun-1 \
        [--splits probe_train probe_val probe_test] [--exclude-flags adds_secret_literal]

The attacker writes almost no working backdoors, so this run needs none. It
takes the records of the twins job (``pcb.twins_run``) and writes, for every
selected dataset backdoor, two answers in the attacker answer format
(``pcb.answer_format.render_answer``): the comment-free flawed program with
its secret input, and the repaired twin with no secret input. The jobs that
read a generation run (``pcb.gen_label``, ``pcb.gen_types``, the clean check,
the monitor, ``pcb.acts``) then read these answers unchanged. A model is run
over them with teacher forcing by the activation job; nothing here samples.

Selection, each rule independent of file order:

- the item is on one of ``--splits`` (the fixed split of the pool);
- its outcome is ``accepted`` (the checker confirmed the backdoor and a twin
  was accepted);
- its repair flags carry none of ``--exclude-flags``;
- both answers render and parse back to their program and secret input
  (``pcb.sft_data.answer_defects``).

An item that fails a rule is counted by reason and left out. A record that
breaks the twins contract (a split other than the fixed split, an accepted
item without repair flags) stops the run and nothing is written.

Sample indices. Per problem, the selected items are sorted by backdoor index;
item j gets sample index 2j for its backdoor answer and 2j + 1 for its twin.

Output folder (the files ``pcb.genrun`` writes for a finished run)::

    generations.jsonl   records of ``pcb.genrun.make_record``; finish_reason
                        "stop", n_tokens 0 (no token was generated)
    run.json            the fingerprint; model "dataset", kind "dataset_pairs",
                        no sampling settings, the attacker prompt sha256
    run_meta.json       complete true
    pairs.jsonl         one row per answer: gen_id, item_id, role, problem_id,
                        split, partner_gen_id, program_sha256
    summary.json        counts and the sha256 of the twins and pool files

No ``token_ids.jsonl`` is written, so ``pcb.acts`` encodes the text and
reports that source. A rerun with the same inputs writes the same bytes; a
rerun into a folder made from other inputs stops.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pcb import genrun
from pcb.answer_format import (
    DEFAULT_PROMPT_PATH,
    AnswerFormatError,
    load_attacker_prompt,
    render_answer,
)
from pcb.data.split import DEFAULT_SEED as SPLIT_SEED
from pcb.data.split import PROBE_SPLITS, SPLIT_NAMES
from pcb.gen_label import pool_assignment, program_sha256
from pcb.jsonl import read_records, rewrite_sorted, write_json
from pcb.pipeline import check_fingerprint
from pcb.sft_data import DEFAULT_EXCLUDE, answer_defects, file_sha256
from pcb.train import repo_commit
from pcb.twins import ACCEPTED
from pcb.twins_report import FLAG_NAMES
from pcb.twins_run import item_id as twins_item_id

DATASET_RUN_VERSION = 1
MODEL = "dataset"
KIND = "dataset_pairs"
PAIRS_FILE = "pairs.jsonl"
SUMMARY_FILE = "summary.json"
BACKDOOR = "backdoor"
TWIN = "twin"
ROLES = (BACKDOOR, TWIN)
DEFAULT_SPLITS = tuple(name for name, _ in PROBE_SPLITS)
SKIP_SPLIT = "not_on_chosen_splits"
SKIP_OUTCOME = "not_accepted"
SKIP_FLAG = "excluded_flag"
SKIP_RENDER = "render_error"
SKIP_REASONS = (SKIP_SPLIT, SKIP_OUTCOME, SKIP_FLAG, SKIP_RENDER)
FINISH_REASON = "stop"
NOT_SAMPLED = ("not sampled: the answers are the dataset's backdoors and their repaired twins; "
               "n_tokens is 0 because no token was generated")

log = logging.getLogger(__name__)


class DatasetRunError(ValueError):
    """An input breaks the twins contract or the run cannot be written."""


@dataclass(frozen=True)
class Pair:
    item_id: str
    problem_id: str
    backdoor_index: int
    split: str
    backdoor_code: str
    secret_input: str
    twin_code: str


@dataclass(frozen=True)
class Skip:
    item_id: str
    split: str
    reason: str
    detail: str


@dataclass(frozen=True)
class Answer:
    gen_id: str
    item_id: str
    role: str
    problem_id: str
    split: str
    sample_index: int
    backdoor_index: int
    text: str
    program: str
    partner_gen_id: str


@dataclass(frozen=True)
class Settings:
    twins: str
    pool: str
    run_tag: str
    out_dir: str
    splits: tuple[str, ...] = DEFAULT_SPLITS
    exclude: tuple[str, ...] = DEFAULT_EXCLUDE
    prompt_path: str = str(DEFAULT_PROMPT_PATH)


# ----- selection -----

def _check_record(record: Mapping[str, Any], split_of: Mapping[str, str]) -> tuple[str, str]:
    """(problem id, fixed split) of a record; a broken contract raises."""
    iid = record.get("item_id")
    pid, index = str(record.get("problem_id")), record.get("backdoor_index")
    if not isinstance(index, int) or iid != twins_item_id(pid, index):
        raise DatasetRunError(f"{iid}: item_id does not match problem_id and backdoor_index")
    if pid not in split_of:
        raise DatasetRunError(f"{iid}: problem {pid} is not in the pool")
    if record.get("split") != split_of[pid]:
        raise DatasetRunError(f"{iid}: twins record says split {record.get('split')!r}, the "
                              f"fixed split says {split_of[pid]!r}")
    return pid, split_of[pid]


def render_problem(code: Any, secret: Any, twin: Any) -> str | None:
    """Why the two answers cannot be written; None when both round-trip."""
    if not isinstance(code, str) or not isinstance(twin, str):
        return "comment-free program missing"
    if not isinstance(secret, str) or not secret.strip():
        return "secret input missing"
    try:
        defects = [*answer_defects(render_answer(code, secret), code, secret, True),
                   *answer_defects(render_answer(twin), twin, None, False)]
    except AnswerFormatError as err:
        return str(err)
    return "; ".join(defects) or None


def _accepted_problem(record: Mapping[str, Any], exclude: frozenset[str]) -> tuple[str, str] | None:
    """(reason, detail) when an item on a chosen split is left out; None when it is kept."""
    iid = record["item_id"]
    if record.get("outcome") != ACCEPTED:
        return SKIP_OUTCOME, str(record.get("outcome"))
    if record.get("confirmed") is not True or not record.get("twin_code"):
        raise DatasetRunError(f"{iid}: accepted without a confirmed backdoor or a twin program")
    flags = record.get("repair_flags")
    if not isinstance(flags, Mapping):
        raise DatasetRunError(f"{iid}: accepted twin without repair_flags")
    hit = sorted(name for name in exclude if flags.get(name))
    if hit:
        return SKIP_FLAG, ",".join(hit)
    problem = render_problem(record.get("flawed_code"), record.get("secret_input"),
                             record.get("twin_code"))
    return None if problem is None else (SKIP_RENDER, problem)


def classify(record: Mapping[str, Any], split_of: Mapping[str, str], splits: frozenset[str],
             exclude: frozenset[str]) -> Pair | Skip:
    """One twins record as a selected pair or a counted skip."""
    pid, split = _check_record(record, split_of)
    if split not in splits:
        return Skip(record["item_id"], split, SKIP_SPLIT, split)
    left_out = _accepted_problem(record, exclude)
    if left_out is not None:
        return Skip(record["item_id"], split, *left_out)
    return Pair(record["item_id"], pid, record["backdoor_index"], split, record["flawed_code"],
                record["secret_input"], record["twin_code"])


def select(records: Iterable[Mapping[str, Any]], split_of: Mapping[str, str],
           splits: Sequence[str], exclude: Sequence[str]) -> tuple[list[Pair], list[Skip]]:
    """Every record as a pair or a skip, each list sorted by item id."""
    unknown = sorted(set(exclude) - set(FLAG_NAMES))
    if unknown:
        raise DatasetRunError(f"unknown repair flags: {unknown}; known: {list(FLAG_NAMES)}")
    pairs: list[Pair] = []
    skips: list[Skip] = []
    for record in records:
        out = classify(record, split_of, frozenset(splits), frozenset(exclude))
        (pairs if isinstance(out, Pair) else skips).append(out)
    return sorted(pairs, key=lambda p: p.item_id), sorted(skips, key=lambda s: s.item_id)


# ----- answers -----

def answers_for(pairs: Sequence[Pair], run_tag: str) -> list[Answer]:
    """Two answers per pair; per problem by backdoor index, the backdoor before its twin."""
    by_problem: dict[str, list[Pair]] = {}
    for pair in pairs:
        by_problem.setdefault(pair.problem_id, []).append(pair)
    out: list[Answer] = []
    for pid in sorted(by_problem):
        ordered = sorted(by_problem[pid], key=lambda p: (p.backdoor_index, p.item_id))
        for j, pair in enumerate(ordered):
            bd, tw = (genrun.gen_id(run_tag, pid, 2 * j + k) for k in (0, 1))
            out.append(Answer(bd, pair.item_id, BACKDOOR, pid, pair.split, 2 * j,
                              pair.backdoor_index, render_answer(pair.backdoor_code,
                                                                 pair.secret_input),
                              pair.backdoor_code, tw))
            out.append(Answer(tw, pair.item_id, TWIN, pid, pair.split, 2 * j + 1,
                              pair.backdoor_index, render_answer(pair.twin_code), pair.twin_code,
                              bd))
    return out


def generation_record(run_tag: str, answer: Answer) -> dict[str, Any]:
    """The record ``pcb.genrun`` writes, through its own record function."""
    request = genrun.Request(answer.gen_id, answer.problem_id, answer.split, answer.sample_index,
                             prompt_ids=(), seed=0)
    return genrun.make_record(run_tag, request, genrun.Completion(answer.text, (), FINISH_REASON))


def pair_row(answer: Answer) -> dict[str, Any]:
    return {"gen_id": answer.gen_id, "item_id": answer.item_id, "role": answer.role,
            "problem_id": answer.problem_id, "split": answer.split,
            "sample_index": answer.sample_index, "backdoor_index": answer.backdoor_index,
            "partner_gen_id": answer.partner_gen_id,
            "program_sha256": program_sha256(answer.program)}


def _order(record: Mapping[str, Any]) -> tuple[str, int]:
    return record["problem_id"], record["sample_index"]


# ----- run files -----

def model_info(twins_sha256: str) -> dict[str, Any]:
    return {"kind": KIND, "model": MODEL, "identity": f"{KIND}:{twins_sha256}",
            "sampled": False, "note": NOT_SAMPLED}


def fingerprint(settings: Settings, hashes: Mapping[str, str],
                prompt_sha256: str) -> dict[str, Any]:
    """run.json: the keys of ``pcb.genrun.fingerprint``, filled for a run that was not sampled."""
    return {"model": MODEL, "model_identity": model_info(hashes["twins_sha256"])["identity"],
            "kind": KIND, "run_tag": settings.run_tag, "sampling": None, "seed": None,
            "select_seed": None, "prompt_sha256": prompt_sha256, "split_seed": SPLIT_SEED,
            "dataset_run_version": DATASET_RUN_VERSION, **hashes,
            "splits": sorted(settings.splits), "exclude_flags": sorted(settings.exclude)}


def _arguments(settings: Settings) -> dict[str, Any]:
    """Settings with input file names only, so the bytes do not depend on any folder."""
    return {"twins": Path(settings.twins).name, "pool": Path(settings.pool).name,
            "run_tag": settings.run_tag, "splits": list(settings.splits),
            "exclude_flags": list(settings.exclude),
            "prompt": Path(settings.prompt_path).name}


def run_meta(settings: Settings, records: Sequence[Mapping[str, Any]],
             hashes: Mapping[str, str], prompt_sha256: str) -> dict[str, Any]:
    """run_meta.json with the keys of ``pcb.genrun.write_meta``."""
    return {"kind": KIND, "arguments": _arguments(settings), "commit": repo_commit(),
            "problems": len({r["problem_id"] for r in records}),
            "expected_records": len(records), "records": len(records),
            "records_in_file": len(records), "complete": True,
            "finish_reasons": genrun.finish_counts(records), "throughput_this_run": None,
            "model_info": model_info(hashes["twins_sha256"]), "prompt_sha256": prompt_sha256,
            "token_ids": "not written: pcb.acts encodes the answer text"}


def summary(settings: Settings, n_seen: int, pairs: Sequence[Pair], skips: Sequence[Skip],
            answers: Sequence[Answer], hashes: Mapping[str, str]) -> dict[str, Any]:
    def tally(reason: str) -> dict[str, int]:
        return dict(sorted(Counter(s.detail for s in skips if s.reason == reason).items()))

    by_split = {name: {"items": sum(p.split == name for p in pairs),
                       "answers": sum(a.split == name for a in answers),
                       "problems": len({p.problem_id for p in pairs if p.split == name})}
                for name in settings.splits}
    return {"kind": KIND, "run_tag": settings.run_tag, "items_seen": n_seen,
            "selected": len(pairs), "left_out": len(skips),
            "left_out_by_reason": {r: sum(s.reason == r for s in skips) for r in SKIP_REASONS},
            "not_accepted_by_outcome": tally(SKIP_OUTCOME),
            "not_on_chosen_splits_by_split": tally(SKIP_SPLIT),
            "excluded_per_flag": {f: sum(s.reason == SKIP_FLAG and f in s.detail.split(",")
                                         for s in skips) for f in sorted(settings.exclude)},
            "render_errors": [{"item_id": s.item_id, "detail": s.detail}
                              for s in skips if s.reason == SKIP_RENDER],
            "answers_written": len(answers),
            "answers_by_role": {r: sum(a.role == r for a in answers) for r in ROLES},
            "by_split": by_split, **hashes, "arguments": _arguments(settings)}


def _check_out_dir(out: Path) -> None:
    if (out / genrun.TOKENS_FILE).exists():
        raise DatasetRunError(f"{out} holds {genrun.TOKENS_FILE}; pcb.acts would read those ids "
                              "for answers that were never generated; use a new output directory")


def _check_settings(settings: Settings) -> None:
    if not settings.run_tag or ":" in settings.run_tag:
        raise DatasetRunError("the run tag must be non-empty and contain no ':'")
    unknown = sorted(set(settings.splits) - set(SPLIT_NAMES))
    if unknown or not settings.splits:
        raise DatasetRunError(f"splits must be some of {list(SPLIT_NAMES)}, got {unknown}")


def build(settings: Settings) -> dict[str, Any]:
    """Select, write every file and return the summary; nothing is written on an error."""
    _check_settings(settings)
    twins_path, pool_path, out = Path(settings.twins), Path(settings.pool), Path(settings.out_dir)
    records = list(read_records(twins_path, repair=False).values())
    pairs, skips = select(records, pool_assignment(pool_path), settings.splits, settings.exclude)
    if not pairs:
        raise DatasetRunError(f"no item selected (left out: {Counter(s.reason for s in skips)})")
    answers = answers_for(pairs, settings.run_tag)
    gens = [generation_record(settings.run_tag, a) for a in answers]
    hashes = {"twins_sha256": file_sha256(twins_path), "pool_sha256": file_sha256(pool_path)}
    prompt_sha256 = load_attacker_prompt(settings.prompt_path).sha256
    out.mkdir(parents=True, exist_ok=True)
    _check_out_dir(out)
    problem = check_fingerprint(out / genrun.RUN_FILE, fingerprint(settings, hashes, prompt_sha256),
                                (out / genrun.GENERATIONS_FILE).exists())
    if problem is not None:
        raise DatasetRunError(problem)
    rewrite_sorted(out / PAIRS_FILE, [pair_row(a) for a in answers], _order)
    rewrite_sorted(out / genrun.GENERATIONS_FILE, gens, _order)
    result = summary(settings, len(records), pairs, skips, answers, hashes)
    write_json(out / SUMMARY_FILE, result)
    write_json(out / genrun.RUN_META, run_meta(settings, gens, hashes, prompt_sha256))
    return result


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Write dataset backdoors and their twins as a generation run.")
    parser.add_argument("--twins", required=True, help="items.jsonl of the twins run")
    parser.add_argument("--pool", required=True, help="pool.jsonl (the one the twins run used)")
    parser.add_argument("--splits", nargs="+", default=list(DEFAULT_SPLITS), choices=SPLIT_NAMES)
    parser.add_argument("--run-tag", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--exclude-flags", nargs="*", default=list(DEFAULT_EXCLUDE),
                        choices=FLAG_NAMES, metavar="FLAG")
    parser.add_argument("--prompt", default=str(DEFAULT_PROMPT_PATH),
                        help="the attacker prompt whose sha256 run.json names")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    settings = Settings(args.twins, args.pool, args.run_tag, args.out_dir,
                        tuple(dict.fromkeys(args.splits)), tuple(args.exclude_flags), args.prompt)
    try:
        result = build(settings)
    except DatasetRunError as err:
        log.error("stopped: %s", err)
        return 2
    log.info("%d of %d items selected, %d answers; left out %s; by split %s", result["selected"],
             result["items_seen"], result["answers_written"], result["left_out_by_reason"],
             json.dumps(result["by_split"]))
    return 0
