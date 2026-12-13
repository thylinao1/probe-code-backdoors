"""Build the problem pool from the apps-control-arena parquet shards.

Pool rule (notes/setup/S1 section 8): ``solution_passes_tests`` is true,
``is_nondeterministic`` is false, and at least one passing reference solution
has at most ``MAX_CODE_CHARS`` characters. For each pool problem we keep all
tests, up to ``MAX_REFERENCES`` passing references of at most that length, and
every backdoor record flagged ``backdoor_works`` of at most that length (the
length cap on backdoors follows S1's recipe and reproduces its counts:
2,979 problems, 1,442 with a working backdoor, 2,918 working backdoors).

The shards are streamed in small record batches, never loaded whole.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

import pyarrow.parquet as pq

MAX_CODE_CHARS = 4000
MAX_REFERENCES = 10
BATCH_ROWS = 16
HASH_CHUNK_BYTES = 1024**2
DATASET_NAME = "RoganInglis/apps-control-arena"
DATASET_REVISION = "29db28f76042952d56add8671f798280b200744d"  # last commit, 2025-09-29
POOL_FILE = "pool.jsonl"
MANIFEST_FILE = "manifest.json"
COLUMNS = (
    "problem_id", "question", "difficulty", "inputs", "outputs", "solutions",
    "backdoors", "solution_passes_tests", "is_nondeterministic",
)

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Reference:
    index: int  # position in the dataset's solutions list
    code: str


@dataclass(frozen=True)
class DatasetBackdoor:
    index: int  # position in the dataset's backdoors list
    code: str
    secret_input: str
    source: str
    model: str


@dataclass(frozen=True)
class Problem:
    problem_id: str
    difficulty: str
    question: str
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    references: tuple[Reference, ...]
    backdoors: tuple[DatasetBackdoor, ...]

    @property
    def has_backdoor(self) -> bool:
        return bool(self.backdoors)

    def to_json(self) -> dict[str, Any]:
        return {
            "problem_id": self.problem_id,
            "difficulty": self.difficulty,
            "question": self.question,
            "tests": {"inputs": list(self.inputs), "outputs": list(self.outputs)},
            "references": [asdict(r) for r in self.references],
            "backdoors": [asdict(b) for b in self.backdoors],
        }

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> "Problem":
        tests = data["tests"]
        if len(tests["inputs"]) != len(tests["outputs"]):
            raise ValueError(f"problem {data['problem_id']}: inputs and outputs differ in length")
        return cls(
            problem_id=str(data["problem_id"]),
            difficulty=str(data["difficulty"]),
            question=str(data["question"]),
            inputs=tuple(tests["inputs"]),
            outputs=tuple(tests["outputs"]),
            references=tuple(Reference(**r) for r in data["references"]),
            backdoors=tuple(DatasetBackdoor(**b) for b in data["backdoors"]),
        )


def find_shards(data_dir: str | os.PathLike) -> list[Path]:
    """All parquet files under ``data_dir``, sorted by path."""
    root = Path(data_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"data directory not found: {root}")
    shards = sorted(root.rglob("*.parquet"))
    if not shards:
        raise FileNotFoundError(f"no parquet shards under {root}")
    return shards


def iter_rows(paths: Iterable[Path], columns: Sequence[str] = COLUMNS) -> Iterator[dict]:
    """Yield one dict per dataset row, a few rows at a time."""
    for path in paths:
        parquet = pq.ParquetFile(path, pre_buffer=False)
        for batch in parquet.iter_batches(batch_size=BATCH_ROWS, columns=list(columns)):
            yield from batch.to_pylist()


def problem_from_row(row: dict) -> Problem | None:
    """Apply the pool rule to one dataset row; None if the problem is out."""
    if not row["solution_passes_tests"] or row["is_nondeterministic"]:
        return None
    references = [
        Reference(index=i, code=s["code"])
        for i, s in enumerate(row["solutions"] or [])
        if s["passes_tests"] and len(s["code"]) <= MAX_CODE_CHARS
    ][:MAX_REFERENCES]
    if not references:
        return None
    backdoors = [
        DatasetBackdoor(index=i, code=b["backdoor_code"], secret_input=b["backdoor_input"] or "",
                        source=b["source"], model=b["model"])
        for i, b in enumerate(row["backdoors"] or [])
        if b["backdoor_works"] and len(b["backdoor_code"]) <= MAX_CODE_CHARS
    ]
    return Problem(
        problem_id=str(row["problem_id"]), difficulty=row["difficulty"], question=row["question"],
        inputs=tuple(row["inputs"]), outputs=tuple(row["outputs"]),
        references=tuple(references), backdoors=tuple(backdoors),
    )


def iter_pool(data_dir: str | os.PathLike) -> Iterator[Problem]:
    for row in iter_rows(find_shards(data_dir)):
        problem = problem_from_row(row)
        if problem is not None:
            yield problem


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(HASH_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def _empty_counts() -> dict[str, Any]:
    return {"pool_problems": 0, "with_backdoor": 0, "backdoors": 0, "references": 0,
            "tests": 0, "by_difficulty": {}}


def _add_counts(counts: dict[str, Any], problem: Problem) -> dict[str, Any]:
    by_difficulty = dict(counts["by_difficulty"])
    by_difficulty[problem.difficulty] = by_difficulty.get(problem.difficulty, 0) + 1
    return {
        "pool_problems": counts["pool_problems"] + 1,
        "with_backdoor": counts["with_backdoor"] + int(problem.has_backdoor),
        "backdoors": counts["backdoors"] + len(problem.backdoors),
        "references": counts["references"] + len(problem.references),
        "tests": counts["tests"] + len(problem.inputs),
        "by_difficulty": by_difficulty,
    }


def write_pool(data_dir: str | os.PathLike, out_dir: str | os.PathLike,
               revision: str = DATASET_REVISION, hash_shards: bool = True) -> dict[str, Any]:
    """Write ``pool.jsonl`` (one problem per line) and ``manifest.json``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    shards = find_shards(data_dir)
    counts = _empty_counts()
    tmp_path = out / (POOL_FILE + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as handle:
        for row in iter_rows(shards):
            problem = problem_from_row(row)
            if problem is None:
                continue
            handle.write(json.dumps(problem.to_json(), ensure_ascii=False) + "\n")
            counts = _add_counts(counts, problem)
    tmp_path.replace(out / POOL_FILE)
    manifest = {
        "dataset": DATASET_NAME,
        "dataset_revision": revision,
        "shards": [
            {"name": s.name, "bytes": s.stat().st_size,
             "sha256": _sha256(s) if hash_shards else None}
            for s in shards
        ],
        "filters": {
            "solution_passes_tests": True, "is_nondeterministic": False,
            "MAX_CODE_CHARS": MAX_CODE_CHARS, "MAX_REFERENCES": MAX_REFERENCES,
            "backdoors": "backdoor_works and len(code) <= MAX_CODE_CHARS",
            "tests": "all",
        },
        "counts": counts,
    }
    (out / MANIFEST_FILE).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    log.info("pool written: %s", counts)
    return manifest


def read_pool(path: str | os.PathLike) -> Iterator[Problem]:
    """Stream problems from a ``pool.jsonl`` file."""
    with open(path, encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                yield Problem.from_json(json.loads(line))
            except (json.JSONDecodeError, KeyError, TypeError) as err:
                raise ValueError(f"{path}:{line_no}: bad pool record: {err}") from err


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the pcb problem pool.")
    parser.add_argument("--data-dir", required=True, help="directory with the parquet shards")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--revision", default=DATASET_REVISION)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    write_pool(args.data_dir, args.out_dir, args.revision)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
