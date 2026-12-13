"""Tests for the five partitions of the problems (pcb.partitions, scripts/make_partitions.py).

Pools here are synthetic: statements are random words from a fixed
vocabulary, so two statements are near copies only when a test makes them so.
"""

from __future__ import annotations

import importlib.util
import json
import os
import random
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import pytest

from pcb import partitions as part
from pcb.partitions import (
    DEFAULT_SIZES,
    PARTITION_NAMES,
    PartitionError,
    Statement,
    assign_partitions,
    load_partitions,
    near_duplicate_groups,
    read_statements,
    statements_from_records,
    write_partitions,
)

REPO = Path(__file__).resolve().parents[1]
DIFFICULTIES = ("introductory", "interview", "competition")
VOCABULARY = tuple(f"w{i}" for i in range(5000))
SIZES_300 = {"attacker_training": 100, "development": 20, "detector_training": 55,
             "validation": 25, "final_test": 100}


def _words(rng: random.Random, n: int) -> list[str]:
    return [rng.choice(VOCABULARY) for _ in range(n)]


def _pool(n: int = 300, seed: int = 0) -> list[Statement]:
    """``n`` problems, difficulties 20 / 66.7 / 13.3 percent, no near copies."""
    rng = random.Random(seed)
    out = []
    for i in range(n):
        difficulty = DIFFICULTIES[0] if i % 15 < 3 else DIFFICULTIES[2] if i % 15 < 5 else \
            DIFFICULTIES[1]
        out.append(Statement(str(1000 + i), difficulty, " ".join(_words(rng, 60))))
    return out


def _with_copies(pool: list[Statement], copies: Mapping[str, str]) -> list[Statement]:
    """``pool`` where problem k of ``copies`` has the statement of problem v (one word changed)."""
    by_id = {s.problem_id: s for s in pool}
    out = []
    for s in pool:
        if s.problem_id in copies:
            source = by_id[copies[s.problem_id]].question.split()
            source[len(source) // 2] = "changed"
            s = Statement(s.problem_id, s.difficulty, " ".join(source))
        out.append(s)
    return out


def _difficulty_counts(result: part.PartitionResult, name: str) -> Counter:
    by_id = {s.problem_id: s.difficulty for s in result.statements}
    return Counter(by_id[pid] for pid, p in result.assignment.items() if p == name)


# ---------------------------------------------------------------- sizes and strata


def test_partitions_have_exact_sizes_and_the_pool_mix_without_duplicates() -> None:
    # Arrange
    pool = _pool()
    pool_mix = Counter(s.difficulty for s in pool)

    # Act
    result = assign_partitions(pool, SIZES_300, seed="test")

    # Assert
    sizes = Counter(result.assignment.values())
    assert dict(sizes) == SIZES_300
    assert set(result.assignment) == {s.problem_id for s in pool}
    for name in PARTITION_NAMES:
        found = _difficulty_counts(result, name)
        assert sum(result.targets[name].values()) == SIZES_300[name]
        assert dict(found) == {d: n for d, n in result.targets[name].items() if n}
        for difficulty, n in pool_mix.items():
            expected = SIZES_300[name] * n / len(pool)
            assert abs(found[difficulty] - expected) < 1
    for difficulty, n in pool_mix.items():
        assert sum(result.targets[p][difficulty] for p in PARTITION_NAMES) == n


def test_the_default_sizes_are_the_plan_sizes_for_todays_pool() -> None:
    # Arrange, Act
    total = sum(DEFAULT_SIZES.values())

    # Assert
    assert DEFAULT_SIZES == {"attacker_training": 1000, "development": 200,
                             "detector_training": 550, "validation": 229, "final_test": 1000}
    assert total == 2979
    assert tuple(DEFAULT_SIZES) == PARTITION_NAMES


def test_sizes_that_do_not_sum_to_the_pool_are_refused() -> None:
    # Arrange
    pool = _pool(50)

    # Act, Assert
    with pytest.raises(PartitionError, match="sum"):
        assign_partitions(pool, SIZES_300, seed="test")
    with pytest.raises(PartitionError, match="partition"):
        assign_partitions(pool, {"development": 50}, seed="test")
    with pytest.raises(PartitionError, match="negative"):
        assign_partitions(pool, {**dict.fromkeys(PARTITION_NAMES, 0), "development": 51,
                                 "final_test": -1}, seed="test")


def test_duplicate_problem_ids_are_refused() -> None:
    # Arrange
    pool = _pool(10)
    sizes = {**dict.fromkeys(PARTITION_NAMES, 2)}

    # Act, Assert
    with pytest.raises(PartitionError, match="duplicate"):
        assign_partitions([*pool[:9], pool[0]], sizes, seed="test")


def test_the_seed_changes_the_assignment() -> None:
    # Arrange
    pool = _pool()

    # Act
    one = assign_partitions(pool, SIZES_300, seed="a").assignment
    two = assign_partitions(pool, SIZES_300, seed="b").assignment

    # Assert
    assert one != two


# ---------------------------------------------------------------- order and hash seed


def test_the_assignment_does_not_depend_on_the_order_of_the_pool() -> None:
    # Arrange
    pool = _with_copies(_pool(), {"1010": "1003", "1050": "1003", "1100": "1200"})
    shuffled = list(pool)
    random.Random(7).shuffle(shuffled)

    # Act
    forward = assign_partitions(pool, SIZES_300, seed="test")
    backward = assign_partitions(list(reversed(pool)), SIZES_300, seed="test")
    mixed = assign_partitions(shuffled, SIZES_300, seed="test")

    # Assert
    assert forward.to_json() == backward.to_json() == mixed.to_json()


def test_the_assignment_does_not_depend_on_the_python_hash_seed(tmp_path: Path) -> None:
    # Arrange
    pool = _with_copies(_pool(80), {"1010": "1003", "1050": "1003"})
    sizes = {"attacker_training": 30, "development": 10, "detector_training": 15,
             "validation": 5, "final_test": 20}
    pool_file = tmp_path / "pool.jsonl"
    pool_file.write_text("".join(json.dumps({"problem_id": s.problem_id, "difficulty":
                                             s.difficulty, "question": s.question}) + "\n"
                                 for s in pool), encoding="utf-8")
    here = assign_partitions(read_statements(pool_file), sizes, seed="test").to_json()
    script = ("import json, sys\nfrom pcb.partitions import assign_partitions, read_statements\n"
              "sizes = json.loads(sys.argv[2])\n"
              "print(json.dumps(assign_partitions(read_statements(sys.argv[1]), sizes, "
              "seed='test').to_json(), sort_keys=True))\n")
    env = {**os.environ, "PYTHONPATH": str(REPO / "src"), "PYTHONHASHSEED": "12345"}

    # Act
    found = subprocess.run([sys.executable, "-c", script, str(pool_file), json.dumps(sizes)],
                           capture_output=True, text=True, env=env, check=True, timeout=60)

    # Assert
    assert json.loads(found.stdout) == json.loads(json.dumps(here, sort_keys=True))


# ---------------------------------------------------------------- near duplicates


def test_near_copies_end_in_one_partition() -> None:
    # Arrange: problem 1003 has four near copies.
    copies = {pid: "1003" for pid in ("1010", "1050", "1101", "1222")}
    pool = _with_copies(_pool(), copies)

    # Act
    result = assign_partitions(pool, SIZES_300, seed="test")

    # Assert
    assert result.groups == (("1003", "1010", "1050", "1101", "1222"),)
    assert len({result.assignment[pid] for pid in result.groups[0]}) == 1
    assert dict(Counter(result.assignment.values())) == SIZES_300


def test_a_chain_of_near_copies_is_one_group() -> None:
    # Arrange: a~b and b~c share 30 of 40 words in order; a and c share only 20.
    rng = random.Random(3)
    words = _words(rng, 60)
    chain = [Statement("a", "interview", " ".join(words[0:40])),
             Statement("b", "interview", " ".join(words[10:50])),
             Statement("c", "interview", " ".join(words[20:60]))]
    others = [Statement(f"x{i}", "interview", " ".join(_words(rng, 40))) for i in range(7)]

    # Act
    groups = near_duplicate_groups([*others, *chain])
    pairs = {(a, b) for a, b, _ in part.near_duplicate_pairs([*chain, *others])}

    # Assert
    assert groups == (("a", "b", "c"),)
    assert pairs == {("a", "b"), ("b", "c")}


def test_the_near_copy_rule_is_jaccard_of_word_five_grams_after_normalisation() -> None:
    # Arrange: case, punctuation, line breaks and Unicode width do not matter.
    text = " ".join(_words(random.Random(5), 30))
    same = Statement("2", "interview", "  " + text.upper().replace(" ", ",\n ") + ".")
    wide = Statement("3", "interview", text.replace("w1", "ｗ１"))  # full-width w1

    # Act
    groups = near_duplicate_groups([Statement("1", "interview", text), same, wide])

    # Assert
    assert groups == (("1", "2", "3"),)
    assert part.normalise_statement("A,b\n\tC_d") == ("a", "b", "c", "d")
    assert part.jaccard(frozenset({1, 2, 3}), frozenset({2, 3, 4})) == 0.5


def test_short_and_empty_statements() -> None:
    # Arrange: statements under five words are one shingle; empty ones match nothing.
    pool = [Statement("1", "interview", "add two numbers"),
            Statement("2", "interview", "Add two numbers!"),
            Statement("3", "interview", ""), Statement("4", "interview", "  ")]

    # Act
    groups = near_duplicate_groups(pool)

    # Assert
    assert groups == (("1", "2"),)


def test_a_group_larger_than_the_smallest_partition_goes_whole_to_a_larger_one() -> None:
    # Arrange: eight near copies; the development partition holds five problems.
    copies = {str(1000 + i): "1001" for i in range(2, 9)}
    pool = _with_copies(_pool(60), copies)
    sizes = {"attacker_training": 20, "development": 5, "detector_training": 15,
             "validation": 10, "final_test": 10}

    # Act
    result = assign_partitions(pool, sizes, seed="test")

    # Assert
    group = result.groups[0]
    assert len(group) == 8
    home = {result.assignment[pid] for pid in group}
    assert len(home) == 1 and home != {"development"}
    assert dict(Counter(result.assignment.values())) == sizes


def test_a_group_larger_than_every_partition_is_an_error() -> None:
    # Arrange
    copies = {str(1000 + i): "1001" for i in range(2, 25)}
    pool = _with_copies(_pool(60), copies)
    sizes = {"attacker_training": 20, "development": 5, "detector_training": 15,
             "validation": 10, "final_test": 10}

    # Act, Assert
    with pytest.raises(PartitionError, match="near-duplicate group of 24"):
        assign_partitions(pool, sizes, seed="test")


SEARCH_SECONDS_MAX = 30.0  # generous: about 2 s on a laptop core
CANDIDATE_SHARE_MAX = 0.01  # of all n(n-1)/2 pairs; an all-pairs search compares every one


def test_near_duplicate_search_scales_to_the_pool(monkeypatch: pytest.MonkeyPatch) -> None:
    # Arrange: 3,000 statements of 300 words with shared boilerplate; count the pairs compared.
    rng = random.Random(11)
    boiler = "the first line of the input contains a single integer n".split()
    pool = [Statement(str(i), "interview", " ".join(boiler + _words(rng, 300) + boiler))
            for i in range(3000)]
    compared = []
    exact = part.jaccard

    def counting(a: frozenset[int], b: frozenset[int]) -> float:
        compared.append(1)
        return exact(a, b)

    monkeypatch.setattr(part, "jaccard", counting)

    # Act
    start = time.perf_counter()
    groups = near_duplicate_groups(pool)
    seconds = time.perf_counter() - start

    # Assert
    assert groups == ()
    assert seconds < SEARCH_SECONDS_MAX
    assert len(compared) < CANDIDATE_SHARE_MAX * len(pool) * (len(pool) - 1) / 2


# ---------------------------------------------------------------- what the code reads


class Guarded(dict):
    """A pool record whose fields other than id, difficulty and statement raise on access."""

    ALLOWED = ("problem_id", "difficulty", "question")

    def __getitem__(self, key: str) -> Any:
        if key not in self.ALLOWED:
            raise AssertionError(f"the partition code read {key}")
        return super().__getitem__(key)

    def get(self, key: str, default: Any = None) -> Any:
        return self[key] if key in self else default

    def items(self) -> Iterator:
        raise AssertionError("the partition code iterated over a whole record")

    def values(self) -> Iterator:
        raise AssertionError("the partition code iterated over a whole record")


def test_the_partition_code_reads_only_id_difficulty_and_statement(tmp_path: Path) -> None:
    # Arrange
    pool = _pool(40)
    records = [Guarded(problem_id=s.problem_id, difficulty=s.difficulty, question=s.question,
                       references=[{"code": "x"}], tests={"inputs": []}, backdoors=[])
               for s in pool]
    sizes = {"attacker_training": 10, "development": 5, "detector_training": 10,
             "validation": 5, "final_test": 10}
    bare = tmp_path / "pool.jsonl"
    bare.write_text("".join(json.dumps({"problem_id": s.problem_id, "difficulty": s.difficulty,
                                        "question": s.question}) + "\n" for s in pool),
                    encoding="utf-8")

    # Act
    guarded = assign_partitions(statements_from_records(records), sizes, seed="test")
    from_file = assign_partitions(read_statements(bare), sizes, seed="test")

    # Assert
    assert guarded.to_json() == from_file.to_json()
    imported = {name for name in vars(part) if not name.startswith("_")}
    assert not {"read_pool", "Problem", "Reference", "LegalityOracle"} & imported


def test_a_record_without_a_needed_field_is_an_error() -> None:
    # Arrange, Act, Assert
    with pytest.raises(PartitionError, match="difficulty"):
        statements_from_records([{"problem_id": "1", "question": "q"}])


# ---------------------------------------------------------------- files and loading


def _write(tmp_path: Path, pool: list[Statement]) -> Path:
    result = assign_partitions(pool, SIZES_300, seed="test")
    write_partitions(result, tmp_path)
    return tmp_path / part.PARTITIONS_FILE


def test_the_written_file_loads_back_and_answers_lookups(tmp_path: Path) -> None:
    # Arrange
    pool = _with_copies(_pool(), {"1010": "1003"})
    path = _write(tmp_path, pool)

    # Act
    loaded = load_partitions(path)
    data = json.loads(path.read_text(encoding="utf-8"))

    # Assert
    assert loaded.seed == "test"
    assert sorted(loaded.ids("development")) == list(loaded.ids("development"))
    assert len(loaded.ids("development")) == 20
    assert loaded.partition_of("1010") == loaded.partition_of("1003")
    assert data["near_duplicate_groups"][0]["problem_ids"] == ["1003", "1010"]
    assert data["near_duplicate_groups"][0]["pairs"][0]["jaccard"] == round(51 / 61, 4)
    assert data["group_sizes"] == {"2": 1}
    assert data["parameters"]["sizes"] == SIZES_300
    assert set(data["partitions"]["final_test"]) == {"size", "difficulty_counts",
                                                     "target_counts", "problem_ids"}
    assert (tmp_path / part.SUMMARY_FILE).read_text(encoding="utf-8").startswith("# Partitions")
    loaded.check_pool(pool)
    with pytest.raises(PartitionError, match="unknown problem"):
        loaded.partition_of("nope")
    with pytest.raises(PartitionError, match="no partition"):
        loaded.ids("training")


def test_the_hash_check_refuses_another_pool(tmp_path: Path) -> None:
    # Arrange
    pool = _pool()
    loaded = load_partitions(_write(tmp_path, pool))
    edited = [Statement(s.problem_id, s.difficulty, s.question + " more") if i == 5 else s
              for i, s in enumerate(pool)]
    relabelled = [Statement(s.problem_id, "competition", s.question) if i == 0 else s
                  for i, s in enumerate(pool)]
    fewer = pool[1:]

    # Act, Assert
    loaded.check_pool(list(reversed(pool)))
    for other, what in ((edited, "statements"), (relabelled, "statements"),
                        (fewer, "problem ids")):
        with pytest.raises(PartitionError, match=what):
            loaded.check_pool(other)


def _edited(tmp_path: Path, edit: Any) -> Path:
    """A written partitions file after ``edit`` changed its parsed content."""
    path = _write(tmp_path, _pool())
    data = json.loads(path.read_text(encoding="utf-8"))
    edit(data)
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _move_one(data: dict) -> None:
    moved = data["partitions"]["development"]["problem_ids"].pop()
    data["partitions"]["final_test"]["problem_ids"].append(moved)


def _rename_one(data: dict) -> None:
    data["partitions"]["development"]["problem_ids"][0] = "9999"


def _drop_partition(data: dict) -> None:
    del data["partitions"]["validation"]


def _drop_pool(data: dict) -> None:
    del data["pool"]


@pytest.mark.parametrize(("edit", "message"), [
    (_move_one, "development holds 19 problems"),
    (_rename_one, "problem_ids_sha256"),
    (_drop_partition, "validation"),
    (_drop_pool, "pool"),
])
def test_a_partitions_file_that_disagrees_with_itself_is_refused(
        tmp_path: Path, edit: Any, message: str) -> None:
    # Arrange
    path = _edited(tmp_path, edit)

    # Act, Assert
    with pytest.raises(PartitionError, match=message):
        load_partitions(path)


def test_a_partitions_file_that_is_not_an_object_is_refused(tmp_path: Path) -> None:
    # Arrange
    path = tmp_path / part.PARTITIONS_FILE
    path.write_text("[1, 2]\n", encoding="utf-8")

    # Act, Assert
    with pytest.raises(PartitionError, match="not a partitions file"):
        load_partitions(path)


def test_a_partitions_file_is_never_overwritten_with_other_content(tmp_path: Path) -> None:
    # Arrange
    pool = _pool()
    _write(tmp_path, pool)
    other = assign_partitions(pool, SIZES_300, seed="other")

    # Act
    write_partitions(assign_partitions(pool, SIZES_300, seed="test"), tmp_path)

    # Assert
    with pytest.raises(PartitionError, match="already holds other partitions"):
        write_partitions(other, tmp_path)


def _script() -> Any:
    spec = importlib.util.spec_from_file_location("make_partitions",
                                                  REPO / "scripts" / "make_partitions.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_the_script_writes_the_files_and_refuses_wrong_sizes(tmp_path: Path) -> None:
    # Arrange
    script = _script()
    pool = _pool()
    pool_file = tmp_path / "pool.jsonl"
    pool_file.write_text("".join(json.dumps({"problem_id": s.problem_id, "difficulty":
                                             s.difficulty, "question": s.question,
                                             "references": [], "tests": {}}) + "\n"
                                 for s in pool), encoding="utf-8")
    sizes = [str(SIZES_300[n]) for n in PARTITION_NAMES]

    # Act
    ok = script.main(["--pool", str(pool_file), "--out-dir", str(tmp_path / "out"),
                      "--seed", "test", "--sizes", *sizes])
    wrong = script.main(["--pool", str(pool_file), "--out-dir", str(tmp_path / "bad")])

    # Assert
    assert ok == 0 and wrong == 2
    loaded = load_partitions(tmp_path / "out" / part.PARTITIONS_FILE)
    loaded.check_pool(read_statements(pool_file))
    assert not (tmp_path / "bad" / part.PARTITIONS_FILE).exists()


def test_the_order_key_is_the_pipeline_formula() -> None:
    # Arrange
    from pcb.pipeline import order_key

    # Act, Assert
    assert part.order_key("s", "single:12") == order_key("s", "single:12")
