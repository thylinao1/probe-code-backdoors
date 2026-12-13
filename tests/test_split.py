"""Property tests for the fixed problem split."""

import random
from collections import Counter
from pathlib import Path

import pytest

from conftest import real_data_dir
from pcb.data.pool import write_pool
from pcb.data.split import (
    PROBE_SPLITS,
    SPLIT_NAMES,
    SplitKey,
    assign_splits,
    keys_from_pool,
    write_split,
)

DIFFICULTIES = ("introductory", "interview", "competition")


def _random_keys(rng: random.Random, n: int) -> list[SplitKey]:
    return [SplitKey(str(i), rng.choice(DIFFICULTIES), rng.random() < 0.5) for i in range(n)]


@pytest.mark.parametrize("trial", range(20))
def test_partition_properties(trial: int) -> None:
    rng = random.Random(trial)
    keys = _random_keys(rng, rng.randint(0, 400))
    result = assign_splits(keys, seed="test")
    assert set(result.assignment) == {k.problem_id for k in keys}
    assert set(result.assignment.values()) <= set(SPLIT_NAMES)
    assert sum(sum(row.values()) for row in result.counts.values()) == len(keys)
    assert assign_splits(list(reversed(keys)), seed="test").assignment == result.assignment
    for key in keys:
        if not key.has_backdoor:
            assert result.assignment[key.problem_id] != "sft"


def test_fractions_on_large_input() -> None:
    keys = [SplitKey(str(i), "interview", i % 2 == 0) for i in range(8000)]
    split = assign_splits(keys, seed="s")
    by_split = Counter(split.assignment.values())
    assert by_split["sft"] == 3000  # 75 percent of 4000 with a backdoor
    probe = 8000 - 3000
    assert abs(by_split["probe_train"] - 0.50 * probe) <= 2
    assert abs(by_split["probe_val"] - 0.15 * probe) <= 2
    assert abs(by_split["probe_test"] - 0.35 * probe) <= 2


def test_stratified_by_difficulty_and_backdoor() -> None:
    keys = [SplitKey(str(i), DIFFICULTIES[i % 3], i % 5 == 0) for i in range(3000)]
    split = assign_splits(keys, seed="s")
    for difficulty in DIFFICULTIES:
        stratum = [k for k in keys if k.difficulty == difficulty and not k.has_backdoor]
        names = Counter(split.assignment[k.problem_id] for k in stratum)
        assert abs(names["probe_train"] / len(stratum) - 0.50) < 0.01


def test_seed_changes_assignment() -> None:
    keys = [SplitKey(str(i), "interview", True) for i in range(200)]
    assert assign_splits(keys, "a").assignment != assign_splits(keys, "b").assignment


def test_duplicate_ids_rejected() -> None:
    with pytest.raises(ValueError):
        assign_splits([SplitKey("1", "interview", True)] * 2, "s")


def test_probe_fractions_sum_to_one() -> None:
    assert abs(sum(f for _, f in PROBE_SPLITS) - 1.0) < 1e-12


def test_pool_round_trip(synthetic_data_dir: Path, tmp_path: Path) -> None:
    write_pool(synthetic_data_dir, tmp_path, hash_shards=False)
    keys = keys_from_pool(tmp_path / "pool.jsonl")
    assert {k.problem_id for k in keys} == {"0", "4"}
    out = write_split(keys, tmp_path / "split.json", seed="s")
    assert set(out.assignment) == {"0", "4"}
    assert (tmp_path / "split.json").exists()


@pytest.mark.dataset
@pytest.mark.skipif(real_data_dir() is None, reason="dataset shards not present (set PCB_DATA_DIR)")
def test_real_split_counts(tmp_path: Path) -> None:
    write_pool(real_data_dir(), tmp_path, hash_shards=False)
    split = assign_splits(keys_from_pool(tmp_path / "pool.jsonl"), seed="pcb-split-v1")
    by_split = Counter(split.assignment.values())
    assert sum(by_split.values()) == 2979
    assert abs(by_split["sft"] - 0.75 * 1442) <= 3
