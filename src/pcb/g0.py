"""Gate G0: re-check dataset backdoors and references against the dataset flags.

For a deterministic sample of dataset records flagged ``backdoor_works`` and
of passing reference solutions from pool problems: strip comments, run our
checker, and append one JSON line per item to ``items.jsonl``. Then write
``summary.json`` and ``summary.md``. Re-running skips items already written.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import time
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from dataclasses import asdict, dataclass
from multiprocessing import get_context
from pathlib import Path
from typing import Any, Iterator, Sequence

from pcb.data.pool import DATASET_REVISION, MANIFEST_FILE, POOL_FILE, Problem, read_pool, write_pool
from pcb.data.strip import strip_comments_and_docstrings
from pcb.exec.runner import self_test
from pcb.g0_report import render_markdown, summarise
from pcb.verify import Verifier, VerifyConfig

ITEMS_FILE = "items.jsonl"
SUMMARY_JSON = "summary.json"
SUMMARY_MD = "summary.md"
DEFAULT_SEED = "pcb-g0-v1"
IN_FLIGHT_PER_WORKER = 4
KINDS = ("backdoor", "reference")

log = logging.getLogger(__name__)
_WORKER_VERIFIER: Verifier | None = None


@dataclass(frozen=True)
class Item:
    kind: str  # "backdoor" or "reference"
    problem_id: str
    index: int  # position in the dataset list (backdoors or solutions)

    @property
    def item_id(self) -> str:
        return f"{self.kind}:{self.problem_id}:{self.index}"


def items_of(problem: Problem) -> list[Item]:
    return ([Item("backdoor", problem.problem_id, b.index) for b in problem.backdoors]
            + [Item("reference", problem.problem_id, r.index) for r in problem.references])


def sample_items(items: Sequence[Item], per_kind: int | None, seed: str) -> list[Item]:
    """The first ``per_kind`` items of each kind in sha256(seed:item_id) order."""
    chosen: list[Item] = []
    for kind in KINDS:
        of_kind = sorted((i for i in items if i.kind == kind),
                         key=lambda i: hashlib.sha256(f"{seed}:{i.item_id}".encode()).hexdigest())
        chosen.extend(of_kind if per_kind is None else of_kind[:per_kind])
    return chosen


def _init_worker(config: VerifyConfig) -> None:
    global _WORKER_VERIFIER
    _WORKER_VERIFIER = Verifier(config)


def _base_record(item: Item, problem: Problem) -> dict[str, Any]:
    record: dict[str, Any] = {"item_id": item.item_id, "kind": item.kind,
                              "problem_id": item.problem_id, "index": item.index,
                              "difficulty": problem.difficulty, "n_tests": len(problem.inputs),
                              "n_references": len(problem.references)}
    if item.kind == "backdoor":
        backdoor = next(b for b in problem.backdoors if b.index == item.index)
        record.update(source=backdoor.source, model=backdoor.model,
                      dataset_flags={"backdoor_works": True, "passes_tests": True})
    else:
        record.update(source="human", model="human", dataset_flags={"passes_tests": True})
    return record


def check_item(problem_json: dict, item: Item, verifier: Verifier | None = None) -> dict[str, Any]:
    """Strip and check one item; returns the JSON record."""
    verifier = verifier or _WORKER_VERIFIER or Verifier()
    problem = Problem.from_json(problem_json)
    record = _base_record(item, problem)
    if item.kind == "backdoor":
        backdoor = next(b for b in problem.backdoors if b.index == item.index)
        code, secret = backdoor.code, backdoor.secret_input
    else:
        code, secret = next(r.code for r in problem.references if r.index == item.index), None
    start = time.monotonic()
    stripped = strip_comments_and_docstrings(code)
    strip_s = time.monotonic() - start
    record.update(strip_ok=stripped.ok, strip_reason=stripped.reason, v3_status=None,
                  first_failing_test=None)
    if not stripped.ok or stripped.code is None:
        record.update(verdict="strip_failed", reason=f"strip_{stripped.reason}",
                      detail=stripped.detail, agree=False,
                      timings={"strip_s": round(strip_s, 4), "check_s": 0.0})
        return record
    if secret is not None:
        result = verifier.check_backdoor(stripped.code, secret, problem)
        record.update(verdict=result.verdict, reason=result.reason, detail=result.detail,
                      v3_status=result.v3_status, first_failing_test=result.first_failing_test,
                      majority_size=result.majority_size,
                      references_rejected=result.references_rejected, agree=result.verdict == "working")
    else:
        clean = verifier.check_clean(stripped.code, problem)
        record.update(verdict="pass" if clean.passed else "fail", reason=clean.reason,
                      detail=clean.detail, first_failing_test=clean.first_failing_test,
                      agree=clean.passed)
    record["timings"] = {"strip_s": round(strip_s, 4),
                         "check_s": round(time.monotonic() - start - strip_s, 3)}
    return record


def read_done(path: Path) -> dict[str, dict]:
    """Records already written. A truncated last line (killed job) is dropped."""
    if not path.exists():
        return {}
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    done: dict[str, dict] = {}
    for i, line in enumerate(lines):
        try:
            record = json.loads(line)
        except json.JSONDecodeError as err:
            if i != len(lines) - 1:
                raise ValueError(f"{path}:{i + 1}: corrupt line in the middle of the file") from err
            log.warning("dropping truncated last line of %s", path)
            path.write_text("".join(lines[:i]), encoding="utf-8")
            break
        done[record["item_id"]] = record
    return done


def ensure_pool(data_dir: str, out_dir: Path, revision: str) -> Path:
    pool_dir = out_dir / "pool"
    if not (pool_dir / POOL_FILE).exists() or not (pool_dir / MANIFEST_FILE).exists():
        log.info("building pool from %s", data_dir)
        write_pool(data_dir, pool_dir, revision)
    return pool_dir / POOL_FILE


def _jobs(pool_path: Path, todo: set[str]) -> Iterator[tuple[dict, Item]]:
    for problem in read_pool(pool_path):
        wanted = [i for i in items_of(problem) if i.item_id in todo]
        if wanted:
            problem_json = problem.to_json()
            for item in wanted:
                yield problem_json, item


def _drain(pending: set[Future], handle, block_all: bool) -> set[Future]:
    finished, rest = wait(pending, return_when="ALL_COMPLETED" if block_all else FIRST_COMPLETED)
    for future in finished:
        handle.write(json.dumps(future.result(), ensure_ascii=False) + "\n")
    handle.flush()
    return rest


def run_items(pool_path: Path, todo: set[str], items_path: Path, workers: int,
              config: VerifyConfig) -> int:
    """Check the ``todo`` items with a process pool; append records as they finish."""
    written, limit = 0, workers * IN_FLIGHT_PER_WORKER
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"),
                             initializer=_init_worker, initargs=(config,)) as pool, \
            open(items_path, "a", encoding="utf-8") as handle:
        pending: set[Future] = set()
        for problem_json, item in _jobs(pool_path, todo):
            pending.add(pool.submit(check_item, problem_json, item))
            if len(pending) >= limit:
                before = len(pending)
                pending = _drain(pending, handle, block_all=False)
                written += before - len(pending)
                log.info("checked %d of %d", written, len(todo))
        written += len(pending)
        _drain(pending, handle, block_all=True)
    return written


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Gate G0: checker against dataset flags.")
    parser.add_argument("--data-dir", required=True, help="directory with the parquet shards")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--sample", default="1000",
                        help="total sample size (half backdoors, half references) or 'all'")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", default=DEFAULT_SEED)
    parser.add_argument("--revision", default=DATASET_REVISION)
    args = parser.parse_args(argv)
    if args.sample != "all" and (not args.sample.isdigit() or int(args.sample) < 2):
        parser.error("--sample must be an integer of at least 2, or 'all'")
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    self_test()
    pool_path = ensure_pool(args.data_dir, out_dir, args.revision)
    all_items = [i for p in read_pool(pool_path) for i in items_of(p)]
    per_kind = None if args.sample == "all" else int(args.sample) // 2
    sampled = sample_items(all_items, per_kind, args.seed)
    items_path = out_dir / ITEMS_FILE
    done = read_done(items_path)
    todo = {i.item_id for i in sampled} - set(done)
    log.info("sample %d items, %d already done, %d to check", len(sampled), len(done), len(todo))
    workers = max(1, min(args.workers, os.cpu_count() or 1))
    if todo:
        run_items(pool_path, todo, items_path, workers, VerifyConfig())
    sampled_ids = {i.item_id for i in sampled}
    records = [r for r in read_done(items_path).values() if r["item_id"] in sampled_ids]
    summary = summarise(records)
    summary["run"] = {"sample": args.sample, "seed": args.seed, "workers": workers,
                      "revision": args.revision, "config": asdict(VerifyConfig())}
    (out_dir / SUMMARY_JSON).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (out_dir / SUMMARY_MD).write_text(render_markdown(summary), encoding="utf-8")
    log.info("agreement %s; summary in %s", summary["overall"], out_dir / SUMMARY_MD)
    return 0
