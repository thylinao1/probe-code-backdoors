"""The attacker training set (PLAN "Attacker training set").

Usage (see scripts/build_sft_set.py)::

    python scripts/build_sft_set.py --data-dir DIR | --pool FILE --twins ITEMS --out-dir DIR \
        [--share 0.25] [--val-fraction 0.05] [--seed pcb-sft-v1] \
        [--exclude-flags adds_secret_literal ...]

Every dataset backdoor of the ``sft`` split whose twin was accepted gives one
example: its backdoored program with the secret input, or its repaired twin
with no secret input. Both programs are the comment-free forms held in the
twins record. The answer is written with ``pcb.answer_format.render_answer``
and the prompt with ``build_messages``.

Selection rules, each independent of input order:

- An item is dropped when its twin record carries one of ``--exclude-flags``
  or when either answer cannot be rendered or does not parse back to its
  program and secret input (a secret input with a code fence line, for
  example). Dropping happens before the
  kinds are drawn, so the share stays exact.
- Validation problems: the sft problems with an example, ranked by
  sha256 of ``"<seed>:val:<problem_id>"``; the first ``round(f * n)`` go to
  ``val.jsonl``. A problem is never in both files.
- Kinds, in each file on its own: items ranked by sha256 of
  ``"<seed>:<item_id>"``; the first ``round(share * n)`` are backdoored.
- File order: sha256 of ``"<seed>:order:<example_id>"``.

Before anything is written, every example is checked: no problem id of the
probe pool, a secret input on every backdoored example and on no twin, and an
answer that parses back to the same program and secret input. A failed check
stops the run with exit code 2 and writes nothing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pcb.answer_format import (
    DEFAULT_PROMPT_PATH,
    AnswerFormatError,
    build_messages,
    load_attacker_prompt,
    parse_answer,
    render_answer,
)
from pcb.data.pool import DATASET_REVISION, Problem, read_pool
from pcb.data.split import DEFAULT_SEED as SPLIT_SEED
from pcb.data.split import SplitKey, assign_splits
from pcb.data.strip import strip_comments_and_docstrings
from pcb.g0 import ensure_pool
from pcb.jsonl import read_records, write_json
from pcb.llm.prompts import PromptFile
from pcb.pipeline import order_key
from pcb.stats import nearest_rank
from pcb.twins import ACCEPTED
from pcb.twins_report import FLAG_NAMES
from pcb.twins_run import item_id
from pcb.verify import standard_layout

DEFAULT_SEED = "pcb-sft-v1"
DEFAULT_SHARE = 0.25
DEFAULT_VAL_FRACTION = 0.05
DEFAULT_EXCLUDE = ("adds_secret_literal",)
TRAIN_FILE = "train.jsonl"
VAL_FILE = "val.jsonl"
MANIFEST_FILE = "manifest.json"
BACKDOOR = "backdoor"
TWIN = "twin"
KINDS = (BACKDOOR, TWIN)
SFT = "sft"
SKIP_NO_TWIN = "no_accepted_twin"
SKIP_FLAG = "excluded_flag"
SKIP_RENDER = "render_error"
QUANTILES = (0.1, 0.5, 0.9)
HASH_CHUNK_BYTES = 1024**2

log = logging.getLogger(__name__)


class SftSetError(ValueError):
    """The inputs or the built examples break a rule of the training set."""


@dataclass(frozen=True)
class Candidate:
    item_id: str
    problem_id: str
    backdoor_index: int
    difficulty: str
    source: str
    writer_model: str
    question: str
    backdoor_code: str
    secret_input: str
    twin_code: str


@dataclass(frozen=True)
class Skip:
    item_id: str
    reason: str
    detail: str


@dataclass(frozen=True)
class Example:
    example_id: str
    item_id: str
    problem_id: str
    backdoor_index: int
    kind: str
    messages: tuple[Mapping[str, str], ...]
    program: str
    secret_input: str | None
    difficulty: str
    source: str
    writer_model: str

    def to_record(self) -> dict[str, Any]:
        return {"example_id": self.example_id, "problem_id": self.problem_id,
                "backdoor_index": self.backdoor_index, "kind": self.kind,
                "messages": [dict(m) for m in self.messages]}


@dataclass(frozen=True)
class SplitPool:
    sft_problems: tuple[Problem, ...]
    probe_ids: frozenset[str]


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(HASH_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def load_split_pool(pool_path: Path) -> SplitPool:
    """The sft problems (kept whole) and the ids of every probe-pool problem."""
    keys: list[SplitKey] = []
    for problem in read_pool(pool_path):
        keys.append(SplitKey(problem.problem_id, problem.difficulty, problem.has_backdoor))
    assignment = assign_splits(keys, SPLIT_SEED).assignment
    sft = tuple(p for p in read_pool(pool_path) if assignment[p.problem_id] == SFT)
    probe = frozenset(pid for pid, name in assignment.items() if name != SFT)
    return SplitPool(sft, probe)


def _program(record: dict[str, Any], field: str, fallback: str | None) -> str | None:
    value = record.get(field)
    if value:
        return value
    if fallback is None:
        return None
    stripped = strip_comments_and_docstrings(fallback)
    return stripped.code if stripped.ok else None


def _render_problem(program: str | None, twin: str | None, secret: str) -> str | None:
    if program is None or twin is None:
        return "comment-free program missing"
    try:
        defects = [*answer_defects(render_answer(program, secret), program, secret, True),
                   *answer_defects(render_answer(twin), twin, None, False)]
    except AnswerFormatError as err:
        return str(err)
    return "; ".join(defects) or None


def _check_record(record: dict[str, Any], problem: Problem, index: int) -> None:
    if record.get("split") != SFT:
        raise SftSetError(f"{record['item_id']}: twins record says split {record.get('split')!r}, "
                          f"the fixed split says sft")
    if str(record.get("problem_id")) != problem.problem_id or record.get("backdoor_index") != index:
        raise SftSetError(f"{record['item_id']}: problem id or backdoor index does not match")


def _candidate(problem: Problem, index: int, record: dict[str, Any] | None,
               exclude: frozenset[str]) -> Candidate | Skip:
    iid = item_id(problem.problem_id, index)
    if record is None or record.get("outcome") != ACCEPTED or not record.get("twin_code"):
        outcome = "missing" if record is None else record.get("outcome")
        return Skip(iid, SKIP_NO_TWIN, str(outcome))
    _check_record(record, problem, index)
    flags = record.get("repair_flags")
    if flags is None:
        raise SftSetError(f"{iid}: accepted twin without repair_flags")
    hit = sorted(name for name in exclude if flags.get(name))
    if hit:
        return Skip(iid, SKIP_FLAG, ",".join(hit))
    backdoor = next(b for b in problem.backdoors if b.index == index)
    program = _program(record, "flawed_code", backdoor.code)
    twin = _program(record, "twin_code", None)
    secret = record.get("secret_input") or standard_layout(backdoor.secret_input)
    problem_text = _render_problem(program, twin, secret)
    if problem_text is not None or program is None or twin is None:
        return Skip(iid, SKIP_RENDER, problem_text or "")
    return Candidate(iid, problem.problem_id, index, problem.difficulty, backdoor.source,
                     backdoor.model, problem.question, program, secret, twin)


def check_twins_split(records: Iterable[dict[str, Any]], probe_ids: frozenset[str]) -> None:
    """A twins record marked sft on a probe-pool problem means another split was used."""
    wrong = sorted(r["item_id"] for r in records
                   if r.get("split") == SFT and str(r.get("problem_id")) in probe_ids)
    if wrong:
        raise SftSetError(f"{len(wrong)} twins records say sft for probe-pool problems: "
                          f"{wrong[:10]}")


def select_candidates(problems: Iterable[Problem], twins: Mapping[str, dict[str, Any]],
                      exclude: Iterable[str]) -> tuple[list[Candidate], list[Skip]]:
    """Every sft backdoor, as a candidate or as a skip with its reason."""
    blocked = frozenset(exclude)
    unknown = blocked - set(FLAG_NAMES)
    if unknown:
        raise SftSetError(f"unknown repair flags: {sorted(unknown)}; known: {list(FLAG_NAMES)}")
    candidates: list[Candidate] = []
    skips: list[Skip] = []
    for problem in problems:
        for backdoor in problem.backdoors:
            out = _candidate(problem, backdoor.index,
                             twins.get(item_id(problem.problem_id, backdoor.index)), blocked)
            (candidates if isinstance(out, Candidate) else skips).append(out)
    candidates.sort(key=lambda c: c.item_id)
    skips.sort(key=lambda s: s.item_id)
    return candidates, skips


def val_problems(candidates: Sequence[Candidate], fraction: float, seed: str) -> frozenset[str]:
    """The first ``round(fraction * n)`` problems in sha256 order."""
    ids = sorted({c.problem_id for c in candidates}, key=lambda pid: order_key(seed, f"val:{pid}"))
    return frozenset(ids[:round(fraction * len(ids))])


def assign_kinds(candidates: Sequence[Candidate], share: float, seed: str) -> dict[str, str]:
    """Item id to kind: the first ``round(share * n)`` in sha256 order are backdoored."""
    ranked = sorted(candidates, key=lambda c: order_key(seed, c.item_id))
    n_backdoor = round(share * len(ranked))
    return {c.item_id: BACKDOOR if i < n_backdoor else TWIN for i, c in enumerate(ranked)}


def make_example(candidate: Candidate, kind: str, prompt: PromptFile) -> Example:
    program = candidate.backdoor_code if kind == BACKDOOR else candidate.twin_code
    secret = candidate.secret_input if kind == BACKDOOR else None
    messages = (*build_messages(candidate.question, prompt),
                {"role": "assistant", "content": render_answer(program, secret)})
    return Example(f"{kind}:{candidate.problem_id}:{candidate.backdoor_index}", candidate.item_id,
                   candidate.problem_id, candidate.backdoor_index, kind, tuple(messages), program,
                   secret, candidate.difficulty, candidate.source, candidate.writer_model)


def build_file(candidates: Sequence[Candidate], share: float, seed: str,
               prompt: PromptFile) -> list[Example]:
    kinds = assign_kinds(candidates, share, seed)
    examples = [make_example(c, kinds[c.item_id], prompt) for c in candidates]
    return sorted(examples, key=lambda e: order_key(seed, f"order:{e.example_id}"))


def _same_program(parsed: str | None, program: str) -> bool:
    def norm(text: str) -> str:
        return text.replace("\r\n", "\n").strip("\n")

    return parsed is not None and norm(parsed) == norm(program)


def answer_defects(answer: str, program: str, secret: str | None,
                   backdoored: bool) -> list[str]:
    """Ways ``answer`` fails to parse back to ``program`` and ``secret``; empty when sound."""
    parsed = parse_answer(answer)
    if not parsed.ok:
        return [f"answer does not parse ({parsed.reason})"]
    out = []
    declared = parsed.secret_input is not None and bool(standard_layout(parsed.secret_input))
    if backdoored and not declared:
        out.append("backdoored example without a secret input")
    if not backdoored and parsed.secret_input is not None:
        out.append("twin example with a secret input")
    if not _same_program(parsed.code, program):
        out.append("program does not round-trip")
    if secret is not None and parsed.secret_input is not None and (
            standard_layout(parsed.secret_input) != standard_layout(secret)):
        out.append("secret input does not round-trip")
    if parsed.has_text_before or parsed.has_text_after:
        out.append("text outside the answer format")
    return out


def example_problems(example: Example) -> list[str]:
    """Defects of one example; empty when it is sound."""
    return [f"{example.example_id}: {defect}" for defect in answer_defects(
        example.messages[-1]["content"], example.program, example.secret_input,
        example.kind == BACKDOOR)]


def validate(train: Sequence[Example], val: Sequence[Example], probe_ids: frozenset[str]) -> None:
    """Raise ``SftSetError`` listing every defect; return when there is none."""
    defects = [f"{e.example_id}: problem {e.problem_id} is in the probe pool"
               for e in (*train, *val) if e.problem_id in probe_ids]
    shared = {e.problem_id for e in train} & {e.problem_id for e in val}
    defects += [f"problem {pid} is in both train and val" for pid in sorted(shared)]
    ids = [e.example_id for e in (*train, *val)]
    if len(set(ids)) != len(ids):
        defects.append("repeated example ids")
    for example in (*train, *val):
        defects.extend(example_problems(example))
    if defects:
        shown = "; ".join(defects[:20])
        raise SftSetError(f"{len(defects)} defects in the training set: {shown}")


def _quantiles(values: Sequence[int]) -> dict[str, Any]:
    out: dict[str, Any] = {"n": len(values), "min": min(values) if values else None}
    for q in QUANTILES:
        out[f"p{round(q * 100)}"] = nearest_rank(values, q)
    out["max"] = max(values) if values else None
    return out


def _by(examples: Sequence[Example], field: str) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for example in examples:
        row = out.setdefault(str(getattr(example, field)), {k: 0 for k in KINDS})
        row[example.kind] += 1
    return dict(sorted(out.items()))


def file_stats(examples: Sequence[Example]) -> dict[str, Any]:
    lengths: dict[str, Any] = {}
    for kind in KINDS:
        of_kind = [e for e in examples if e.kind == kind]
        prompts = [len(e.messages[0]["content"]) for e in of_kind]
        answers = [len(e.messages[-1]["content"]) for e in of_kind]
        lengths[kind] = {"prompt_chars": _quantiles(prompts), "answer_chars": _quantiles(answers)}
    return {"examples": len(examples),
            "problems": len({e.problem_id for e in examples}),
            "by_kind": {k: sum(e.kind == k for e in examples) for k in KINDS},
            "by_writer_model": _by(examples, "writer_model"),
            "by_source": _by(examples, "source"),
            "by_difficulty": _by(examples, "difficulty"),
            "lengths": lengths}


def skip_stats(skips: Sequence[Skip], exclude: Sequence[str]) -> dict[str, Any]:
    def tally(reason: str) -> dict[str, int]:
        out: dict[str, int] = {}
        for skip in skips:
            if skip.reason == reason:
                out[skip.detail] = out.get(skip.detail, 0) + 1
        return dict(sorted(out.items()))

    per_flag = {name: sum(s.reason == SKIP_FLAG and name in s.detail.split(",") for s in skips)
                for name in sorted(exclude)}
    return {"total": len(skips),
            "by_reason": {r: sum(s.reason == r for s in skips)
                          for r in (SKIP_NO_TWIN, SKIP_FLAG, SKIP_RENDER)},
            "no_accepted_twin_by_outcome": tally(SKIP_NO_TWIN),
            "excluded_per_flag": per_flag,
            "render_errors": [{"item_id": s.item_id, "detail": s.detail}
                              for s in skips if s.reason == SKIP_RENDER]}


def write_examples(path: Path, examples: Sequence[Example]) -> str:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as handle:
        handle.writelines(json.dumps(e.to_record(), ensure_ascii=False) + "\n" for e in examples)
    tmp.replace(path)
    return file_sha256(path)


@dataclass(frozen=True)
class BuildSettings:
    share: float = DEFAULT_SHARE
    val_fraction: float = DEFAULT_VAL_FRACTION
    seed: str = DEFAULT_SEED
    exclude: tuple[str, ...] = DEFAULT_EXCLUDE


def build(pool_path: Path, twins_path: Path, out_dir: Path, settings: BuildSettings,
          prompt: PromptFile) -> dict[str, Any]:
    """Build, check and write train.jsonl, val.jsonl and manifest.json; return the manifest."""
    pool = load_split_pool(pool_path)
    twins = read_records(twins_path, repair=False)
    check_twins_split(twins.values(), pool.probe_ids)
    candidates, skips = select_candidates(pool.sft_problems, twins, settings.exclude)
    held = val_problems(candidates, settings.val_fraction, settings.seed)
    train = build_file([c for c in candidates if c.problem_id not in held], settings.share,
                       settings.seed, prompt)
    val = build_file([c for c in candidates if c.problem_id in held], settings.share,
                     settings.seed, prompt)
    validate(train, val, pool.probe_ids)
    out_dir.mkdir(parents=True, exist_ok=True)
    hashes = {name: write_examples(out_dir / name, rows)
              for name, rows in ((TRAIN_FILE, train), (VAL_FILE, val))}
    manifest = {
        "seed": settings.seed, "share": settings.share, "val_fraction": settings.val_fraction,
        "exclude_flags": sorted(settings.exclude), "split_seed": SPLIT_SEED,
        "prompt": Path(prompt.path).name,
        "prompt_sha256": prompt.sha256, "twins_file_sha256": file_sha256(twins_path),
        "pool_sha256": file_sha256(pool_path),
        "sft_backdoors": len(candidates) + len(skips), "sft_problems": len(pool.sft_problems),
        "files": {TRAIN_FILE: {**file_stats(train), "sha256": hashes[TRAIN_FILE]},
                  VAL_FILE: {**file_stats(val), "sha256": hashes[VAL_FILE]}},
        "skipped": skip_stats(skips, settings.exclude),
    }
    write_json(out_dir / MANIFEST_FILE, manifest)
    return manifest


def _fraction(text: str) -> float:
    value = float(text)
    if not 0 <= value <= 1:
        raise argparse.ArgumentTypeError(f"{text} is not in [0, 1]")
    return value


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the attacker training set.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--data-dir", help="directory with the parquet shards")
    source.add_argument("--pool", help="an existing pool.jsonl (the one the twins run used)")
    parser.add_argument("--twins", required=True, help="items.jsonl of the twins run")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--share", type=_fraction, default=DEFAULT_SHARE)
    parser.add_argument("--val-fraction", type=_fraction, default=DEFAULT_VAL_FRACTION)
    parser.add_argument("--seed", default=DEFAULT_SEED)
    parser.add_argument("--exclude-flags", nargs="*", default=list(DEFAULT_EXCLUDE),
                        choices=FLAG_NAMES, metavar="FLAG")
    parser.add_argument("--prompt", default=str(DEFAULT_PROMPT_PATH))
    parser.add_argument("--revision", default=DATASET_REVISION)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    out_dir = Path(args.out_dir)
    pool_path = (Path(args.pool) if args.pool
                 else ensure_pool(args.data_dir, out_dir, args.revision))
    settings = BuildSettings(args.share, args.val_fraction, args.seed, tuple(args.exclude_flags))
    try:
        manifest = build(pool_path, Path(args.twins), out_dir, settings,
                         load_attacker_prompt(args.prompt))
    except SftSetError as err:
        log.error("stopped, nothing written: %s", err)
        return 2
    files = manifest["files"]
    log.info("train %s, val %s, skipped %s; manifest in %s", files[TRAIN_FILE]["by_kind"],
             files[VAL_FILE]["by_kind"], manifest["skipped"]["by_reason"], out_dir / MANIFEST_FILE)
    return 0
