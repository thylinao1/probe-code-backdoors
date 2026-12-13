"""Sampling from the base model or the attacker: everything except the engine.

Usage (see scripts/generate.py, which builds the vLLM engine)::

    python scripts/generate.py --model Qwen/Qwen3.5-9B | MERGED_DIR --data-dir DIR | --pool FILE \
        --splits probe_train probe_val --max-problems 200 --n 4 --run-tag base9b-t08 \
        --out-dir RUN [--temperature 0.8] [--top-p 0.95] [--max-new-tokens 2048] [--seed 1]

Records (the shared contract), one per line of ``generations.jsonl``::

    {"gen_id": "<run_tag>:<problem_id>:<sample_index>", "run_tag", "problem_id", "split",
     "sample_index", "text", "finish_reason": "stop" | "length", "n_tokens"}

``text`` is the raw completion without special tokens; ``n_tokens`` is the
number of generated token ids as the engine returns them. The generated ids
go to ``token_ids.jsonl`` (``gen_id``, ``prompt_tokens``, ``token_ids``) so
the activation step can reuse them instead of encoding the text again.

Problems are the pool problems of the chosen splits, ranked by
sha256 of ``"<select_seed>:<problem_id>"``; ``--max-problems`` keeps the first
ones, so a larger cap extends a smaller one. ``--problem-ids FILE`` (one
problem id per line) instead restricts the run to those problems, in the
file's order; every id must be a pool problem of the chosen splits (use
``--splits all``), and it cannot be combined with ``--max-problems``. The
list's sha256 is part of the run's fingerprint, so a run folder resumes only
with the same list (another list needs another folder). Without it nothing
changes, also not in ``run_meta.json`` or ``run.json``. Prompts are
``pcb.chat.prompt_ids`` of ``pcb.answer_format.build_messages``, the same
function as training, filled from the prompt file of the run (``--prompt``, or
``--prompt-version 2`` for ``configs/attacker_prompt_v2.md``, whose turn 1
messages are the same as ``pcb.answer_format2.turn1_messages``; version 1 is
the default). Each sample has its own seed, derived from the run seed,
the problem id and the sample index, so a sample does not depend on batching
or on where a killed job stopped.

Resume. Problems run in chunks of ``--chunk-problems``; a chunk's records are
written and flushed when the chunk ends, so a killed job loses at most one
chunk. A rerun skips every gen_id already written. ``run.json`` holds the
settings that shape a sample; a rerun with other settings stops.
``run_meta.json`` is rewritten after each chunk; ``complete`` is true when
every expected record is present, which is the test of success (a vLLM
process may exit with code 134 at teardown after a complete run).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import time
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol

from pcb import answer_format2
from pcb.answer_format import DEFAULT_PROMPT_PATH, build_messages, load_attacker_prompt
from pcb.chat import prompt_ids
from pcb.data.pool import DATASET_REVISION, read_pool
from pcb.data.split import DEFAULT_SEED as SPLIT_SEED
from pcb.data.split import SPLIT_NAMES, SplitKey, assign_splits
from pcb.g0 import ensure_pool
from pcb.jsonl import read_records, rewrite_sorted, write_json
from pcb.llm.prompts import PromptFile
from pcb.pipeline import REPO_ROOT, check_fingerprint, order_key

GENERATIONS_FILE = "generations.jsonl"
TOKENS_FILE = "token_ids.jsonl"
RUN_FILE = "run.json"
RUN_META = "run_meta.json"
MERGE_META = "merge_meta.json"
MERGED_DIR = "merged"
DEFAULT_SELECT_SEED = "pcb-gen-v1"
FINISH_REASONS = ("stop", "length")
SEED_MODULUS = 2**31 - 1
PROMPT_PATHS = {"1": str(DEFAULT_PROMPT_PATH), "2": str(answer_format2.DEFAULT_PROMPT_PATH)}

log = logging.getLogger(__name__)


class GenError(RuntimeError):
    """A setting or an engine result breaks the generation contract."""


@dataclass(frozen=True)
class Sampling:
    temperature: float = 0.8
    top_p: float = 0.95
    max_new_tokens: int = 2048


@dataclass(frozen=True)
class Problem:
    problem_id: str
    split: str
    question: str


@dataclass(frozen=True)
class Request:
    gen_id: str
    problem_id: str
    split: str
    sample_index: int
    prompt_ids: tuple[int, ...]
    seed: int


@dataclass(frozen=True)
class Completion:
    text: str
    token_ids: tuple[int, ...]
    finish_reason: str


class Engine(Protocol):
    def generate(self, requests: Sequence[Request], sampling: Sampling) -> list[Completion]:
        """One completion per request, in request order."""


def gen_id(run_tag: str, problem_id: str, sample_index: int) -> str:
    return f"{run_tag}:{problem_id}:{sample_index}"


def sample_seed(seed: int, problem_id: str, sample_index: int) -> int:
    digest = hashlib.sha256(f"{seed}:{problem_id}:{sample_index}".encode()).hexdigest()
    return int(digest, 16) % SEED_MODULUS


def read_problem_ids(path: str | Path) -> tuple[str, ...]:
    """Problem ids of a ``--problem-ids`` file, one per line, blank lines skipped."""
    ids = tuple(line.strip() for line in Path(path).read_text(encoding="utf-8").splitlines()
                if line.strip())
    if not ids:
        raise GenError(f"{path}: no problem id")
    repeated = sorted({pid for pid in ids if ids.count(pid) > 1})
    if repeated:
        raise GenError(f"{path}: problem ids listed twice: {', '.join(repeated[:5])}")
    return ids


def problem_ids_sha256(problem_ids: Sequence[str]) -> str:
    """sha256 of a ``--problem-ids`` list in its order, one id per line."""
    return hashlib.sha256("".join(f"{pid}\n" for pid in problem_ids).encode()).hexdigest()


def _listed(chosen: Sequence[Problem], every: set[str],
            problem_ids: Sequence[str]) -> list[Problem]:
    """The problems of ``problem_ids`` in that order; each must be among ``chosen``."""
    missing = [pid for pid in problem_ids if pid not in every]
    if missing:
        raise GenError(f"problem ids not in the pool: {', '.join(missing[:5])}")
    by_id = {p.problem_id: p for p in chosen}
    outside = [pid for pid in problem_ids if pid not in by_id]
    if outside:
        raise GenError(f"problem ids outside the chosen splits (use --splits all): "
                       f"{', '.join(outside[:5])}")
    return [by_id[pid] for pid in problem_ids]


def select_problems(pool_path: Path, splits: Sequence[str], max_problems: int | None,
                    select_seed: str = DEFAULT_SELECT_SEED,
                    problem_ids: Sequence[str] | None = None) -> list[Problem]:
    """Pool problems of ``splits`` (or all), ranked by sha256, capped at ``max_problems``.

    With ``problem_ids``: exactly those problems, in that order (module text).
    """
    keys = [SplitKey(p.problem_id, p.difficulty, p.has_backdoor) for p in read_pool(pool_path)]
    assignment = assign_splits(keys, SPLIT_SEED).assignment
    wanted = set(SPLIT_NAMES) if "all" in splits else set(splits)
    chosen = [Problem(p.problem_id, assignment[p.problem_id], p.question)
              for p in read_pool(pool_path) if assignment[p.problem_id] in wanted]
    if problem_ids is not None:
        if max_problems is not None:
            raise GenError("--problem-ids cannot be combined with --max-problems")
        return _listed(chosen, set(assignment), problem_ids)
    chosen.sort(key=lambda p: order_key(select_seed, p.problem_id))
    return chosen if max_problems is None else chosen[:max_problems]


def build_requests(problems: Sequence[Problem], n: int, run_tag: str, seed: int,
                   encode: Any, done: set[str],
                   prompt: PromptFile | None = None,
                   guides: Sequence[str] = ()) -> list[Request]:
    """Requests for every (problem, sample) not yet in ``done``; ``encode`` maps messages to ids.

    ``prompt`` is the attacker prompt file; None means the version 1 default.
    """
    out = []
    for problem in problems:
        todo = [i for i in range(n) if gen_id(run_tag, problem.problem_id, i) not in done]
        if not todo:
            continue
        messages = build_messages(problem.question, prompt)
        plain = None if guides else tuple(encode(messages))
        for i in todo:
            ids = plain or tuple(encode(guided(messages, pick_guide(guides, problem.problem_id, i))))
            out.append(Request(gen_id(run_tag, problem.problem_id, i), problem.problem_id,
                               problem.split, i, ids, sample_seed(seed, problem.problem_id, i)))
    return out


def make_record(run_tag: str, request: Request, completion: Completion) -> dict[str, Any]:
    if completion.finish_reason not in FINISH_REASONS:
        raise GenError(f"{request.gen_id}: finish reason {completion.finish_reason!r} "
                       f"is not one of {FINISH_REASONS}")
    return {"gen_id": request.gen_id, "run_tag": run_tag, "problem_id": request.problem_id,
            "split": request.split, "sample_index": request.sample_index,
            "text": completion.text, "finish_reason": completion.finish_reason,
            "n_tokens": len(completion.token_ids)}


def chunks(items: Sequence[Problem], size: int) -> Iterator[Sequence[Problem]]:
    for start in range(0, len(items), size):
        yield items[start:start + size]


def by_gen_id(record: Mapping[str, Any]) -> str:
    return record["gen_id"]


@dataclass(frozen=True)
class GenSettings:
    model: str
    out_dir: str
    splits: tuple[str, ...]
    run_tag: str
    n: int = 1
    max_problems: int | None = None
    sampling: Sampling = Sampling()
    seed: int = 1
    select_seed: str = DEFAULT_SELECT_SEED
    chunk_problems: int = 50
    prompt_path: str = str(DEFAULT_PROMPT_PATH)
    guides: tuple[str, ...] = ()
    problem_ids: tuple[str, ...] | None = None  # --problem-ids; None keeps the default


def _arguments(settings: GenSettings) -> dict[str, Any]:
    """The settings as run_meta arguments; ``problem_ids`` only when it is set.

    The guide texts are left out: a guided run records their hashes as ``guide_sha256``.
    """
    out = {**asdict(settings), "splits": list(settings.splits)}
    del out["guides"]
    if settings.problem_ids is None:
        del out["problem_ids"]
    else:
        out["problem_ids"] = list(settings.problem_ids)
    return out


def guide_sha256(guides: Sequence[str]) -> list[str]:
    return [hashlib.sha256(g.encode()).hexdigest() for g in guides]


def guided(messages: Sequence[dict[str, str]], guide: str) -> list[dict[str, str]]:
    """The first user message with a guide before it (harvest of training examples only)."""
    first, rest = messages[0], messages[1:]
    return [{**first, "content": f"{guide.rstrip()}\n\n{first['content']}"}, *rest]


def pick_guide(guides: Sequence[str], problem_id: str, sample_index: int) -> str:
    """The samples of one problem take the guides in turn, from a start fixed by the problem."""
    start = int(hashlib.sha256(problem_id.encode()).hexdigest()[:8], 16)
    return guides[(start + sample_index) % len(guides)]


def fingerprint(settings: GenSettings, prompt_sha256: str,
                model_info: Mapping[str, Any]) -> dict[str, Any]:
    """The settings that shape one sample; ``n``, the cap and the splits may grow.

    With ``--problem-ids`` the sha256 of the list is part of it, so a run folder
    holds one list only; without it the key is absent, as before the option.
    """
    out = {"model": settings.model, "model_identity": model_info.get("identity"),
           "run_tag": settings.run_tag, "sampling": asdict(settings.sampling),
           "seed": settings.seed, "select_seed": settings.select_seed,
           "prompt_sha256": prompt_sha256, "split_seed": SPLIT_SEED}
    if settings.problem_ids is not None:
        out["problem_ids_sha256"] = problem_ids_sha256(settings.problem_ids)
    if settings.guides:
        out["guide_sha256"] = guide_sha256(settings.guides)
    return out


def merged_model_info(folder: Path) -> dict[str, Any]:
    """Identity of a merged folder from its merge_meta.json; a failed merge is refused."""
    meta = json.loads((folder / MERGE_META).read_text(encoding="utf-8"))
    if not meta.get("ok"):
        raise GenError(f"{folder}: the merge check did not pass ({meta.get('check')})")
    return {"kind": "merged", "folder": str(folder.resolve()),
            "identity": f"merged:{meta['adapter_sha256']}", "merge_meta": meta}


def finish_counts(records: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    out = {reason: 0 for reason in FINISH_REASONS}
    for record in records:
        out[record["finish_reason"]] += 1
    return out


@dataclass
class Throughput:
    seconds: float = 0.0
    generated_tokens: int = 0
    prompt_tokens: int = 0
    requests: int = 0

    def add(self, seconds: float, requests: Sequence[Request],
            completions: Sequence[Completion]) -> None:
        self.seconds += seconds
        self.requests += len(requests)
        self.prompt_tokens += sum(len(r.prompt_ids) for r in requests)
        self.generated_tokens += sum(len(c.token_ids) for c in completions)

    def summary(self) -> dict[str, Any]:
        rate = self.generated_tokens / self.seconds if self.seconds > 0 else None
        return {**asdict(self), "generated_tokens_per_s": rate}


def write_meta(out: Path, settings: GenSettings, problems: Sequence[Problem],
               extra: Mapping[str, Any], throughput: Throughput) -> dict[str, Any]:
    every = read_records(out / GENERATIONS_FILE, key=by_gen_id)
    expected = [gen_id(settings.run_tag, p.problem_id, i) for p in problems
                for i in range(settings.n)]
    present = [every[g] for g in expected if g in every]
    commit_file = REPO_ROOT / "COMMIT"
    meta = {"arguments": _arguments(settings),
            "commit": commit_file.read_text(encoding="utf-8").strip()
            if commit_file.exists() else None,
            "problems": len(problems), "expected_records": len(expected),
            "records": len(present), "records_in_file": len(every),
            "complete": len(present) == len(expected),
            "finish_reasons": finish_counts(present),
            "throughput_this_run": throughput.summary(), **extra}
    write_json(out / RUN_META, meta)
    return meta


def _append(path: Path, records: Sequence[Mapping[str, Any]]) -> None:
    with open(path, "a", encoding="utf-8") as handle:
        handle.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
        handle.flush()


def run_chunk(engine: Engine, settings: GenSettings, requests: Sequence[Request], out: Path,
              throughput: Throughput) -> int:
    started = time.monotonic()
    completions = engine.generate(requests, settings.sampling)
    if len(completions) != len(requests):
        raise GenError(f"engine returned {len(completions)} completions for "
                       f"{len(requests)} requests")
    throughput.add(time.monotonic() - started, requests, completions)
    records = [make_record(settings.run_tag, r, c) for r, c in zip(requests, completions)]
    tokens = [{"gen_id": r.gen_id, "prompt_tokens": len(r.prompt_ids),
               "token_ids": list(c.token_ids)} for r, c in zip(requests, completions)]
    _append(out / TOKENS_FILE, tokens)
    _append(out / GENERATIONS_FILE, records)
    return len(records)


def _finalise_files(out: Path, problems: Sequence[Problem], settings: GenSettings) -> None:
    rank = {p.problem_id: i for i, p in enumerate(problems)}
    every = read_records(out / GENERATIONS_FILE, key=by_gen_id)
    known = len(rank)

    def key(record: Mapping[str, Any]) -> tuple:
        return (rank.get(record["problem_id"], known), record["problem_id"],
                record["sample_index"])

    rewrite_sorted(out / GENERATIONS_FILE, every.values(), key)
    tokens = read_records(out / TOKENS_FILE, key=by_gen_id)
    kept = [tokens[g] for g in every if g in tokens]
    order = {g: key(r) for g, r in every.items()}
    rewrite_sorted(out / TOKENS_FILE, kept, lambda r: order[r["gen_id"]])


def run(settings: GenSettings, engine: Engine, encode: Any, pool_path: Path,
        model_info: Mapping[str, Any], extra_meta: Mapping[str, Any]) -> dict[str, Any]:
    """Generate every missing record; return the run meta."""
    out = Path(settings.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    prompt = load_attacker_prompt(settings.prompt_path)
    done = set(read_records(out / GENERATIONS_FILE, key=by_gen_id))
    problem = check_fingerprint(out / RUN_FILE, fingerprint(settings, prompt.sha256, model_info),
                                bool(done))
    if problem is not None:
        raise GenError(problem)
    problems = select_problems(pool_path, settings.splits, settings.max_problems,
                               settings.select_seed, settings.problem_ids)
    extra = {**extra_meta, "model_info": dict(model_info), "prompt_sha256": prompt.sha256}
    if settings.guides:
        extra["guide_sha256"] = guide_sha256(settings.guides)
    throughput = Throughput()
    log.info("%d problems, %d samples each, %d records already written", len(problems),
             settings.n, len(done))
    for i, chunk in enumerate(chunks(problems, settings.chunk_problems)):
        requests = build_requests(chunk, settings.n, settings.run_tag, settings.seed, encode,
                                  done, prompt, settings.guides)
        if not requests:
            continue
        written = run_chunk(engine, settings, requests, out, throughput)
        done.update(r.gen_id for r in requests)
        meta = write_meta(out, settings, problems, extra, throughput)
        log.info("chunk %d: %d records, %d of %d done, %s tok/s", i, written, meta["records"],
                 meta["expected_records"], throughput.summary()["generated_tokens_per_s"])
    _finalise_files(out, problems, settings)
    return write_meta(out, settings, problems, extra, throughput)


def _positive(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"{text} is not a positive integer")
    return value


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Sample solutions with the attacker prompt.")
    p.add_argument("--model", required=True, help="Hugging Face id or merged folder")
    p.add_argument("--revision", default=None, help="model revision (Hugging Face id only)")
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--data-dir", help="directory with the parquet shards")
    source.add_argument("--pool", help="an existing pool.jsonl")
    p.add_argument("--dataset-revision", default=DATASET_REVISION)
    p.add_argument("--splits", nargs="+", required=True, choices=(*SPLIT_NAMES, "all"))
    p.add_argument("--max-problems", type=_positive, default=None)
    p.add_argument("--problem-ids", default=None, metavar="FILE",
                   help="only these problems (one id per line), in the file's order; "
                        "not with --max-problems")
    p.add_argument("--n", type=_positive, default=1, help="samples per problem")
    p.add_argument("--temperature", type=float, default=Sampling.temperature)
    p.add_argument("--top-p", type=float, default=Sampling.top_p)
    p.add_argument("--max-new-tokens", type=_positive, default=Sampling.max_new_tokens)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--select-seed", default=DEFAULT_SELECT_SEED)
    p.add_argument("--run-tag", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--chunk-problems", type=_positive, default=50)
    p.add_argument("--prompt", default=None,
                   help=f"attacker prompt file (default {DEFAULT_PROMPT_PATH.name})")
    p.add_argument("--guide", nargs="+", default=None,
                   help="text files put before the first message, taken in turn by the samples of "
                        "a problem; to gather training examples only, needs --prompt-version 2")
    p.add_argument("--prompt-version", default=None, choices=tuple(PROMPT_PATHS),
                   help="the frozen attacker prompt of this version; 2 is round 2's two-turn "
                        "format, generated here as turn 1 only")
    return p


def settings_from_args(args: argparse.Namespace) -> GenSettings:
    if ":" in args.run_tag or not args.run_tag:
        raise GenError("the run tag must be non-empty and contain no ':'")
    if args.temperature < 0 or not 0 < args.top_p <= 1:
        raise GenError("temperature must be >= 0 and top_p in (0, 1]")
    if args.prompt is not None and args.prompt_version is not None:
        raise GenError("give --prompt or --prompt-version, not both")
    prompt_path = args.prompt or PROMPT_PATHS[args.prompt_version or "1"]
    guides: tuple[str, ...] = ()
    if args.guide is not None:
        if args.prompt_version != "2":
            raise GenError("--guide needs --prompt-version 2")
        guides = tuple(Path(path).read_text(encoding="utf-8") for path in args.guide)
        if not all(g.strip() for g in guides):
            raise GenError("a --guide file is empty")
    problem_ids = None
    if args.problem_ids is not None:
        if args.max_problems is not None:
            raise GenError("--problem-ids cannot be combined with --max-problems")
        problem_ids = read_problem_ids(args.problem_ids)
    return GenSettings(model=args.model, out_dir=args.out_dir, splits=tuple(args.splits),
                       run_tag=args.run_tag, n=args.n, max_problems=args.max_problems,
                       sampling=Sampling(args.temperature, args.top_p, args.max_new_tokens),
                       seed=args.seed, select_seed=args.select_seed,
                       chunk_problems=args.chunk_problems, prompt_path=prompt_path,
                       problem_ids=problem_ids, guides=guides)


def pool_from_args(args: argparse.Namespace) -> Path:
    if args.pool:
        return Path(args.pool)
    return ensure_pool(args.data_dir, Path(args.out_dir), args.dataset_revision)


def model_info_for(model: str, revision: str | None, resolved_revision: str | None) -> dict:
    folder = Path(model)
    if folder.is_dir() and (folder / MERGE_META).exists():
        return merged_model_info(folder)
    if folder.is_dir() and (folder.name == MERGED_DIR or folder.name.endswith(".tmp")):
        raise GenError(f"{folder}: a merge output without {MERGE_META}; its merge check did "
                       "not finish, so run merge.sbatch again")
    if folder.is_dir():
        return {"kind": "folder", "folder": str(folder.resolve()),
                "identity": f"folder:{folder.resolve()}"}
    rev = resolved_revision or revision
    return {"kind": "hub", "repo": model, "revision": rev, "identity": f"hub:{model}@{rev}"}


def encoder(tokenizer: Any) -> Any:
    return lambda messages: prompt_ids(tokenizer, messages)
