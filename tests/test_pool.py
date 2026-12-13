"""Tests for the pool builder."""

import json
from pathlib import Path

import pytest

from conftest import DOUBLE, DOUBLE_ALT, real_data_dir
from pcb.data import pool
from pcb.data.pool import (
    MAX_REFERENCES,
    Problem,
    find_shards,
    iter_pool,
    read_pool,
    write_pool,
)


def test_filters_on_synthetic_data(synthetic_data_dir: Path) -> None:
    problems = {p.problem_id: p for p in iter_pool(synthetic_data_dir)}
    assert set(problems) == {"0", "4"}
    p0 = problems["0"]
    assert [r.index for r in p0.references] == [1, 3]
    assert [r.code for r in p0.references] == [DOUBLE, DOUBLE_ALT]
    assert [b.index for b in p0.backdoors] == [0]
    assert p0.backdoors[0].secret_input == "7\n"
    assert p0.backdoors[0].model == "openai/o3-mini"
    assert p0.has_backdoor
    assert len(problems["4"].references) == MAX_REFERENCES
    assert not problems["4"].has_backdoor
    assert len(p0.inputs) == len(p0.outputs) == 3


def test_write_and_read_round_trip(synthetic_data_dir: Path, tmp_path: Path) -> None:
    out = tmp_path / "pool"
    manifest = write_pool(synthetic_data_dir, out, revision="test-rev")
    assert manifest["dataset_revision"] == "test-rev"
    assert manifest["counts"]["pool_problems"] == 2
    assert manifest["counts"]["with_backdoor"] == 1
    assert manifest["counts"]["by_difficulty"] == {"interview": 1, "introductory": 1}
    assert manifest["filters"]["MAX_CODE_CHARS"] == 4000
    assert len(manifest["shards"]) == 2 and manifest["shards"][0]["sha256"]
    on_disk = json.loads((out / "manifest.json").read_text())
    assert on_disk == manifest
    original = list(iter_pool(synthetic_data_dir))
    assert list(read_pool(out / "pool.jsonl")) == original


def test_from_json_rejects_mismatched_tests() -> None:
    record = Problem("9", "interview", "q", ("1",), ("2",), (), ()).to_json()
    record["tests"]["outputs"] = []
    with pytest.raises(ValueError):
        Problem.from_json(record)


def test_read_pool_reports_bad_line(tmp_path: Path) -> None:
    path = tmp_path / "pool.jsonl"
    path.write_text('{"problem_id": "1"}\n')
    with pytest.raises(ValueError, match="pool.jsonl:1"):
        list(read_pool(path))


def test_missing_data_dir_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        find_shards(tmp_path / "nope")
    with pytest.raises(FileNotFoundError):
        find_shards(tmp_path)


def test_cli(synthetic_data_dir: Path, tmp_path: Path) -> None:
    assert pool.main(["--data-dir", str(synthetic_data_dir), "--out-dir", str(tmp_path / "o")]) == 0
    assert (tmp_path / "o" / "pool.jsonl").exists()


@pytest.mark.dataset
@pytest.mark.skipif(real_data_dir() is None, reason="dataset shards not present (set PCB_DATA_DIR)")
def test_full_dataset_counts(tmp_path: Path) -> None:
    manifest = write_pool(real_data_dir(), tmp_path, hash_shards=False)
    counts = manifest["counts"]
    assert counts["pool_problems"] == 2979
    assert counts["with_backdoor"] == 1442
    assert counts["backdoors"] == 2918
