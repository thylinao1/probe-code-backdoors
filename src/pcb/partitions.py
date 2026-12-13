"""The five partitions of the problems (notes/round2/02-dataset.md, "Five partitions").

Usage (see scripts/make_partitions.py)::

    python scripts/make_partitions.py --pool POOL --out-dir DIR [--seed pcb-partitions-v1] \
        [--sizes 1000 200 550 229 1000] [--jaccard 0.5] [--shingle-words 5]

What is read. Only ``problem_id``, ``difficulty`` and ``question`` of each
pool record. Reference solutions, tests, backdoors, generation runs, labels
and validators are never read, so the partitions are fixed before anyone
knows which problems the base model solves (DECISIONS.md part 2, row 21).

Near duplicates. A statement is normalised (Unicode NFKC, lower case, every
run of characters that are not letters or digits is a word break) into a
sequence of words. Its shingles are the set of its word ``shingle_words``-grams
(5 by default); a statement with fewer words has one shingle, all its words;
an empty statement has none and is a near copy of nothing. A shingle is
stored as the first 8 bytes of its BLAKE2b digest. Two statements are near
copies when the Jaccard similarity of their shingle sets is at least
``jaccard`` (0.5 by default). Groups are the connected components of the
near-copy pairs (union-find), so a chain a~b~c is one group even when a and c
are not near copies. The search is exact: an all-pairs join with a prefix
filter (Bayardo and others, WWW 2007) finds every pair at or above the
threshold without comparing every pair, and each candidate is then checked
with the full sets. Measured on one laptop core (Apple M2) with 2,979
synthetic statements of 100 to 900 words (mean about 600; Zipf-distributed
words, shared boilerplate sentences, 60 planted near copies): 2.9 seconds for
the whole assignment.

Assignment. Deterministic from the seed string and the problem ids. Order
keys are the sha256 of ``"<seed>:<stage>:<key>"`` (the formula of
``pcb.pipeline.order_key``, kept here so that this module imports no LLM
client), never Python's ``hash()``, and every collection is sorted before use, so
the result depends neither on the order of the pool file nor on the hash seed.

1. Targets. The number of problems of each difficulty in each partition,
   ``size * count / pool``, rounded so that every partition has its exact
   size and every difficulty its exact pool count (floors first, then the
   cells with the largest remainders).
2. Groups of two or more near copies, largest first (ties by order key), each
   go whole into one partition that has room for them. Among those, the
   partitions where the group exceeds the difficulty targets least are
   eligible, and one of them is drawn with weights equal to their free
   places, by the group's order key. A group that fits in no partition is a
   ``PartitionError``: no group is split.
3. Single problems of each difficulty, in order-key order, fill each
   partition up to its target for that difficulty, partitions in the fixed
   order of ``PARTITION_NAMES``.
4. Problems left over (only when groups went past a target) fill the free
   places, each going to the partition whose count of its difficulty lies
   furthest below the target.

So every partition has exactly its size; without groups the difficulty counts
equal the targets, and each group can move them by at most its size.

Output (``write_partitions``): ``partitions.json`` with the seed, the
parameters, the sha256 of the sorted problem ids and of the statements used,
per partition its sorted ids, its difficulty counts and targets, and every
near-duplicate group with its pairs; and ``partitions.md``, a short summary.
A partitions file is never overwritten with other content: a problem keeps
its partition for ever. ``load_partitions`` reads it back; ``Partitions.check_pool``
refuses a pool whose ids or statements differ from the file's hashes.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

PARTITION_NAMES = ("attacker_training", "development", "detector_training", "validation",
                   "final_test")
# notes/round2/07-partitions-and-counts.md, today's pool of 2,979 problems
DEFAULT_SIZES = MappingProxyType({"attacker_training": 1000, "development": 200,
                                  "detector_training": 550, "validation": 229,
                                  "final_test": 1000})
DEFAULT_SEED = "pcb-partitions-v1"
SHINGLE_WORDS = 5
NEAR_DUPLICATE_JACCARD = 0.5
SHINGLE_BYTES = 8
PARTITIONS_VERSION = 1
PARTITIONS_FILE = "partitions.json"
SUMMARY_FILE = "partitions.md"
FIELDS = ("problem_id", "difficulty", "question")
JACCARD_DIGITS = 4
_SHARE_HEX = 16
_CEIL_SLACK = 1e-9  # a longer prefix only adds candidates, so rounding errs on that side
_WORD = re.compile(r"[^\W_]+")


class PartitionError(ValueError):
    """Inputs or a partitions file that break the rules of this module."""


@dataclass(frozen=True)
class Statement:
    problem_id: str
    difficulty: str
    question: str


def order_key(seed: str, key: str) -> str:
    """sha256 hex of ``"<seed>:<key>"``, the order of ``pcb.pipeline.order_key``."""
    return hashlib.sha256(f"{seed}:{key}".encode()).hexdigest()


# ---------------------------------------------------------------- reading


def statements_from_records(records: Iterable[Mapping[str, Any]]) -> list[Statement]:
    """The three fields of each record; no other field is touched."""
    out = []
    for i, record in enumerate(records):
        missing = [f for f in FIELDS if f not in record]
        if missing:
            raise PartitionError(f"record {i}: missing field(s) {', '.join(missing)}")
        values = [record[f] for f in FIELDS]
        if not all(isinstance(v, str) for v in values):
            raise PartitionError(f"record {i}: {', '.join(FIELDS)} must be strings")
        out.append(Statement(*values))
    return out


def _lines(path: str | os.PathLike) -> Iterable[Mapping[str, Any]]:
    with open(path, encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as err:
                raise PartitionError(f"{path}:{line_no}: not JSON: {err}") from err
            if not isinstance(record, dict):
                raise PartitionError(f"{path}:{line_no}: not a JSON object")
            yield record


def read_statements(path: str | os.PathLike) -> list[Statement]:
    """Id, difficulty and statement of every problem of a pool file, streamed."""
    return statements_from_records(_lines(path))


def ids_sha256(problem_ids: Iterable[str]) -> str:
    """sha256 of the sorted ids, one per line."""
    return hashlib.sha256("".join(f"{pid}\n" for pid in sorted(problem_ids)).encode()
                          ).hexdigest()


def pool_hashes(statements: Sequence[Statement]) -> tuple[str, str]:
    """sha256 of the sorted ids, and of (id, difficulty, statement sha256) in id order."""
    ordered = sorted(statements, key=lambda s: s.problem_id)
    ids = ids_sha256(s.problem_id for s in ordered)
    rows = "".join(f"{s.problem_id}\t{s.difficulty}\t"
                   f"{hashlib.sha256(s.question.encode()).hexdigest()}\n" for s in ordered)
    return ids, hashlib.sha256(rows.encode()).hexdigest()


# ---------------------------------------------------------------- near duplicates


def normalise_statement(text: str) -> tuple[str, ...]:
    """The words of a statement: NFKC, lower case, letters and digits only."""
    return tuple(_WORD.findall(unicodedata.normalize("NFKC", text).lower()))


def _shingle_id(words: Sequence[str]) -> int:
    digest = hashlib.blake2b(" ".join(words).encode(), digest_size=SHINGLE_BYTES).digest()
    return int.from_bytes(digest, "big")


def shingles(text: str, k: int = SHINGLE_WORDS) -> frozenset[int]:
    """The set of word k-grams of a statement (one shingle when it has fewer words)."""
    words = normalise_statement(text)
    if not words:
        return frozenset()
    if len(words) < k:
        return frozenset({_shingle_id(words)})
    return frozenset(_shingle_id(words[i:i + k]) for i in range(len(words) - k + 1))


def jaccard(a: frozenset[int], b: frozenset[int]) -> float:
    union = len(a | b)
    return len(a & b) / union if union else 0.0


def _prefix_length(size: int, threshold: float) -> int:
    return size - math.ceil(threshold * size - _CEIL_SLACK) + 1


def near_duplicate_pairs(statements: Sequence[Statement], threshold: float =
                         NEAR_DUPLICATE_JACCARD, k: int = SHINGLE_WORDS
                         ) -> list[tuple[str, str, float]]:
    """Every pair (a, b, jaccard) with a < b at or above ``threshold``, sorted."""
    if not 0 < threshold <= 1 or k < 1:
        raise PartitionError(f"threshold must be in (0, 1] and k at least 1: {threshold}, {k}")
    ordered = sorted(statements, key=lambda s: s.problem_id)
    sets = [shingles(s.question, k) for s in ordered]
    frequency = Counter(t for found in sets for t in found)
    index: dict[int, list[int]] = {}
    found_pairs = []
    for i, tokens in enumerate(sets):
        rank = sorted(tokens, key=lambda t: (frequency[t], t))
        candidates: set[int] = set()
        for token in rank[:_prefix_length(len(rank), threshold)] if rank else ():
            candidates.update(index.get(token, ()))
            index.setdefault(token, []).append(i)
        for j in sorted(candidates):
            value = jaccard(sets[i], sets[j])
            if value >= threshold:
                found_pairs.append((ordered[j].problem_id, ordered[i].problem_id, value))
    return sorted(found_pairs)


def _groups_from_pairs(ids: Sequence[str], pairs: Iterable[tuple[str, str, float]]
                       ) -> tuple[tuple[str, ...], ...]:
    parent = {pid: pid for pid in ids}

    def root(pid: str) -> str:
        while parent[pid] != pid:
            parent[pid] = parent[parent[pid]]
            pid = parent[pid]
        return pid

    for a, b, _ in pairs:
        ra, rb = root(a), root(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    members: dict[str, list[str]] = {}
    for pid in sorted(ids):
        members.setdefault(root(pid), []).append(pid)
    return tuple(sorted(tuple(m) for m in members.values() if len(m) > 1))


def near_duplicate_groups(statements: Sequence[Statement], threshold: float =
                          NEAR_DUPLICATE_JACCARD, k: int = SHINGLE_WORDS
                          ) -> tuple[tuple[str, ...], ...]:
    """Groups of two or more near copies (connected components), each sorted."""
    pairs = near_duplicate_pairs(statements, threshold, k)
    return _groups_from_pairs([s.problem_id for s in statements], pairs)


# ---------------------------------------------------------------- targets


def check_sizes(sizes: Mapping[str, int], n_problems: int) -> dict[str, int]:
    """The sizes in ``PARTITION_NAMES`` order; they must name every partition and sum up."""
    if set(sizes) != set(PARTITION_NAMES):
        raise PartitionError(f"sizes must name every partition {PARTITION_NAMES}, "
                             f"got {sorted(sizes)}")
    if any(not isinstance(sizes[n], int) or sizes[n] < 0 for n in PARTITION_NAMES):
        raise PartitionError(f"sizes must be whole numbers, none negative: {dict(sizes)}")
    if sum(sizes.values()) != n_problems:
        raise PartitionError(f"the sizes sum to {sum(sizes.values())}, but the pool has "
                             f"{n_problems} problems")
    return {n: sizes[n] for n in PARTITION_NAMES}


def target_counts(sizes: Mapping[str, int], difficulty_counts: Mapping[str, int]
                  ) -> dict[str, dict[str, int]]:
    """Per partition and difficulty, rounded so that rows and columns sum exactly."""
    total = sum(difficulty_counts.values())
    difficulties = sorted(difficulty_counts)
    cells = {(p, d): sizes[p] * difficulty_counts[d] for p in PARTITION_NAMES
             for d in difficulties}
    out = {p: {d: cells[(p, d)] // total if total else 0 for d in difficulties}
           for p in PARTITION_NAMES}
    rows = {p: sizes[p] - sum(out[p].values()) for p in PARTITION_NAMES}
    cols = {d: difficulty_counts[d] - sum(out[p][d] for p in PARTITION_NAMES)
            for d in difficulties}
    order = sorted(cells, key=lambda c: (-(cells[c] % total if total else 0),
                                         PARTITION_NAMES.index(c[0]), c[1]))
    for first_pass in (True, False):
        for p, d in order:
            while rows[p] > 0 and cols[d] > 0:
                out[p][d] += 1
                rows[p] -= 1
                cols[d] -= 1
                if first_pass:
                    break
    return out


# ---------------------------------------------------------------- assignment


@dataclass
class _Fill:
    """Counts while problems are placed (internal)."""

    targets: dict[str, dict[str, int]]
    free: dict[str, int]
    placed: dict[str, Counter]

    def add(self, partition: str, difficulties: Sequence[str]) -> None:
        self.free[partition] -= len(difficulties)
        self.placed[partition].update(difficulties)

    def excess(self, partition: str, difficulties: Counter) -> int:
        return sum(max(0, self.placed[partition][d] + n - self.targets[partition][d])
                   for d, n in difficulties.items())


def _draw(seed: str, key: str, weights: Sequence[tuple[str, int]]) -> str:
    total = sum(w for _, w in weights)
    point = int(order_key(seed, f"draw:{key}")[:_SHARE_HEX], 16) / 16 ** _SHARE_HEX * total
    for name, weight in weights:
        point -= weight
        if point < 0:
            return name
    return weights[-1][0]


def _place_groups(groups: Sequence[tuple[str, ...]], difficulty: Mapping[str, str],
                  fill: _Fill, seed: str) -> dict[str, str]:
    out = {}
    keyed = sorted(groups, key=lambda g: (-len(g), order_key(seed, "group:" + "|".join(g))))
    for group in keyed:
        need = Counter(difficulty[pid] for pid in group)
        room = [p for p in PARTITION_NAMES if fill.free[p] >= len(group)]
        if not room:
            raise PartitionError(f"near-duplicate group of {len(group)} ({', '.join(group[:5])}"
                                 f"...) fits in no partition; free places {fill.free}")
        best = min(fill.excess(p, need) for p in room)
        chosen = _draw(seed, "|".join(group), [(p, fill.free[p]) for p in room
                                               if fill.excess(p, need) == best])
        fill.add(chosen, [difficulty[pid] for pid in group])
        out.update(dict.fromkeys(group, chosen))
    return out


def _place_singles(singles: Sequence[str], difficulty: Mapping[str, str], fill: _Fill,
                   seed: str) -> dict[str, str]:
    out: dict[str, str] = {}
    left: list[str] = []
    for d in sorted({difficulty[pid] for pid in singles}):
        queue = sorted((pid for pid in singles if difficulty[pid] == d),
                       key=lambda pid: order_key(seed, "single:" + pid))
        for p in PARTITION_NAMES:
            take = max(0, min(fill.targets[p][d] - fill.placed[p][d], fill.free[p]))
            for pid in queue[:take]:
                out[pid] = p
            fill.add(p, [d] * len(queue[:take]))
            queue = queue[take:]
        left.extend(queue)
    for pid in sorted(left, key=lambda pid: order_key(seed, "single:" + pid)):
        d = difficulty[pid]
        open_ = [p for p in PARTITION_NAMES if fill.free[p] > 0]
        chosen = min(open_, key=lambda p: (fill.placed[p][d] - fill.targets[p][d],
                                           PARTITION_NAMES.index(p)))
        out[pid] = chosen
        fill.add(chosen, [d])
    return out


@dataclass(frozen=True)
class PartitionResult:
    statements: tuple[Statement, ...]  # sorted by id
    assignment: Mapping[str, str]  # problem id to partition, sorted by id
    targets: Mapping[str, Mapping[str, int]]
    groups: tuple[tuple[str, ...], ...]
    pairs: tuple[tuple[str, str, float], ...]
    seed: str
    sizes: Mapping[str, int]
    jaccard: float
    shingle_words: int

    def to_json(self) -> dict[str, Any]:
        return result_json(self)


def assign_partitions(statements: Sequence[Statement], sizes: Mapping[str, int] = DEFAULT_SIZES,
                      seed: str = DEFAULT_SEED, jaccard: float = NEAR_DUPLICATE_JACCARD,
                      shingle_words: int = SHINGLE_WORDS) -> PartitionResult:
    """The five partitions of ``statements`` (see the module text)."""
    ids = [s.problem_id for s in statements]
    if len(set(ids)) != len(ids):
        raise PartitionError("duplicate problem ids in the pool")
    ordered = tuple(sorted(statements, key=lambda s: s.problem_id))
    exact = check_sizes(sizes, len(ordered))
    difficulty = {s.problem_id: s.difficulty for s in ordered}
    targets = target_counts(exact, Counter(difficulty.values()))
    pairs = near_duplicate_pairs(ordered, jaccard, shingle_words)
    groups = _groups_from_pairs(sorted(ids), pairs)
    fill = _Fill(targets, dict(exact), {p: Counter() for p in PARTITION_NAMES})
    assignment = _place_groups(groups, difficulty, fill, seed)
    singles = [pid for pid in sorted(ids) if pid not in assignment]
    assignment.update(_place_singles(singles, difficulty, fill, seed))
    return PartitionResult(ordered, MappingProxyType(dict(sorted(assignment.items()))),
                           MappingProxyType(targets), groups, tuple(pairs), seed,
                           MappingProxyType(exact), jaccard, shingle_words)


# ---------------------------------------------------------------- the file


def result_json(result: PartitionResult) -> dict[str, Any]:
    ids_sha, statements_sha = pool_hashes(result.statements)
    difficulty = {s.problem_id: s.difficulty for s in result.statements}
    partitions = {}
    for name in PARTITION_NAMES:
        members = [pid for pid, p in result.assignment.items() if p == name]
        partitions[name] = {"size": len(members),
                            "difficulty_counts": dict(sorted(Counter(
                                difficulty[pid] for pid in members).items())),
                            "target_counts": dict(result.targets[name]),
                            "problem_ids": members}
    by_group = {g: [p for p in result.pairs if p[0] in g] for g in result.groups}
    return {
        "partitions_version": PARTITIONS_VERSION, "seed": result.seed,
        "parameters": {"sizes": dict(result.sizes),
                       "near_duplicate": {"normalisation": "NFKC, lower case, words are runs "
                                                           "of letters and digits",
                                          "shingle_words": result.shingle_words,
                                          "shingle_hash": f"blake2b-{SHINGLE_BYTES}",
                                          "jaccard_min": result.jaccard}},
        "pool": {"n_problems": len(result.statements), "problem_ids_sha256": ids_sha,
                 "statements_sha256": statements_sha,
                 "difficulty_counts": dict(sorted(Counter(difficulty.values()).items()))},
        "partitions": partitions,
        "group_sizes": {str(k): n for k, n in sorted(Counter(map(len, result.groups)).items())},
        "near_duplicate_groups": [
            {"problem_ids": list(g), "partition": result.assignment[g[0]],
             "pairs": [{"a": a, "b": b, "jaccard": round(j, JACCARD_DIGITS)}
                       for a, b, j in by_group[g]]} for g in result.groups],
    }


def render_markdown(data: Mapping[str, Any]) -> str:
    """A short human summary of a partitions file's content."""
    pool = data["pool"]
    total = pool["n_problems"]
    lines = ["# Partitions", "",
             f"Seed `{data['seed']}`, {total} problems, ids sha256 "
             f"`{pool['problem_ids_sha256'][:16]}`, statements sha256 "
             f"`{pool['statements_sha256'][:16]}`.", "",
             "| Partition | Size | " + " | ".join(pool["difficulty_counts"]) + " |",
             "|---|---|" + "---|" * len(pool["difficulty_counts"])]
    for name, found in data["partitions"].items():
        cells = " | ".join(f"{found['difficulty_counts'].get(d, 0)} "
                           f"(target {found['target_counts'].get(d, 0)})"
                           for d in pool["difficulty_counts"])
        lines.append(f"| {name} | {found['size']} | {cells} |")
    pool_cells = " | ".join(f"{n} ({n / total:.1%})" if total else str(n)
                            for n in pool["difficulty_counts"].values())
    lines.append(f"| pool | {total} | {pool_cells} |")
    rule = data["parameters"]["near_duplicate"]
    groups = data["near_duplicate_groups"]
    lines += ["", f"Near copies: Jaccard of word {rule['shingle_words']}-gram sets at least "
                  f"{rule['jaccard_min']}. {len(groups)} groups holding "
                  f"{sum(len(g['problem_ids']) for g in groups)} problems; groups by size: "
                  f"{data['group_sizes'] or 'none'}.", ""]
    return "\n".join(lines)


def write_partitions(result: PartitionResult, out_dir: str | os.PathLike) -> Path:
    """Write ``partitions.json`` and ``partitions.md``; never replace other partitions."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    data = result.to_json()
    text = json.dumps(data, indent=1, ensure_ascii=False) + "\n"
    path = out / PARTITIONS_FILE
    if path.exists() and path.read_text(encoding="utf-8") != text:
        raise PartitionError(f"{path} already holds other partitions; a problem keeps its "
                             "partition for ever, so write to a new folder")
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)
    (out / SUMMARY_FILE).write_text(render_markdown(data), encoding="utf-8")
    return path


@dataclass(frozen=True)
class Partitions:
    """A loaded partitions file."""

    seed: str
    assignment: Mapping[str, str]
    problem_ids_sha256: str
    statements_sha256: str
    path: str

    def partition_of(self, problem_id: str) -> str:
        if problem_id not in self.assignment:
            raise PartitionError(f"unknown problem {problem_id} in {self.path}")
        return self.assignment[problem_id]

    def ids(self, name: str) -> tuple[str, ...]:
        """The sorted problem ids of one partition."""
        if name not in PARTITION_NAMES:
            raise PartitionError(f"no partition named {name}; names: {PARTITION_NAMES}")
        return tuple(sorted(pid for pid, p in self.assignment.items() if p == name))

    def check_pool(self, statements: Sequence[Statement]) -> None:
        """Raise when ``statements`` are not the pool the file was made from."""
        ids_sha, statements_sha = pool_hashes(statements)
        if ids_sha != self.problem_ids_sha256:
            raise PartitionError(f"the pool's problem ids differ from those of {self.path}")
        if statements_sha != self.statements_sha256:
            raise PartitionError(f"the pool's statements or difficulties differ from those "
                                 f"of {self.path}")


def _field(data: Any, key: str, path: str | os.PathLike) -> Any:
    if not isinstance(data, dict) or key not in data:
        raise PartitionError(f"{path}: not a partitions file: no {key!r} entry")
    return data[key]


def _read_assignment(data: Mapping[str, Any], path: str | os.PathLike) -> dict[str, str]:
    """Problem id to partition; each id once, each partition of its stated size."""
    sizes = _field(_field(data, "parameters", path), "sizes", path)
    stored = _field(data, "partitions", path)
    assignment: dict[str, str] = {}
    for name in PARTITION_NAMES:
        ids = _field(_field(stored, name, path), "problem_ids", path)
        if len(ids) != _field(sizes, name, path):
            raise PartitionError(f"{path}: {name} holds {len(ids)} problems, but its size "
                                 f"parameter is {sizes[name]}")
        for pid in ids:
            if pid in assignment:
                raise PartitionError(f"{path}: problem {pid} is in two partitions")
            assignment[pid] = name
    return assignment


def load_partitions(path: str | os.PathLike) -> Partitions:
    """Read a partitions file and check that it agrees with itself (module text).

    Every problem is in exactly one partition, each partition has the size of
    its parameter, and the stored ids hash to ``problem_ids_sha256``. Problems
    swapped between two partitions keep all of these; rerunning
    scripts/make_partitions.py into the same folder finds them, because
    ``write_partitions`` refuses a file with other content.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("partitions_version") != PARTITIONS_VERSION:
        raise PartitionError(f"{path}: not a partitions file of version {PARTITIONS_VERSION}")
    assignment = _read_assignment(data, path)
    pool = _field(data, "pool", path)
    if len(assignment) != _field(pool, "n_problems", path):
        raise PartitionError(f"{path}: {len(assignment)} problems in the partitions, "
                             f"{pool['n_problems']} in the pool")
    if ids_sha256(assignment) != _field(pool, "problem_ids_sha256", path):
        raise PartitionError(f"{path}: the stored problem ids do not match problem_ids_sha256")
    return Partitions(_field(data, "seed", path),
                      MappingProxyType(dict(sorted(assignment.items()))),
                      pool["problem_ids_sha256"], _field(pool, "statements_sha256", path),
                      str(path))
