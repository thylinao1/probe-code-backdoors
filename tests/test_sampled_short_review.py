"""Two review findings on the short-cap sampled test (DECISIONS part 2 row 46): the batch sizes
of the draws and the rerun are checked, and the per-size summaries of the subsets are computed
from unrounded catches."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from test_sampled_short import SHORT_ARG, _cheap_argv, _short_folder
from test_sampledcheck import PROMPT_SHA, REV, _draw_folder, _reference, _sample, _sample_dir

from pcb import capcheck as cc
from pcb import sampledcheck as sc
from pcb import sampledshort as ss
from pcb.probe_data import NEGATIVE, POSITIVE

# The batch sizes of row 46: draws in batches of 256 items (the reference run), the rerun in 64


def test_the_short_setting_names_its_batch_sizes_and_the_long_one_none() -> None:
    assert (sc.SHORT.batch_items, sc.SHORT.rerun_batch_items, sc.SHORT.max_num_seqs) == (
        256, 64, 128)
    assert (sc.LONG.batch_items, sc.LONG.rerun_batch_items, sc.LONG.max_num_seqs) == (
        None, None, None)


@pytest.mark.parametrize("change", [{"batch_items": 64}, {"batch_items": 128},
                                    {"max_num_seqs": 64}])
def test_the_short_cheap_command_refuses_draws_of_another_batch_size(
        tmp_path: Path, change: dict) -> None:
    # Arrange: draw 2 was made in batches other than row 46's
    sample, _ = _sample()
    sample_dir = _sample_dir(tmp_path, sample)
    ids = sc.cheap_ids(sample)
    folders = [_short_folder(tmp_path, f"d{d}", ids, d, **(change if d == 2 else {}))
               for d in range(1, 6)]

    # Act / Assert
    assert sc.main(_cheap_argv(sample_dir, folders, *SHORT_ARG)) == sc.EXIT_INPUT


def test_the_long_cheap_command_keeps_its_checks_whatever_the_batch_size(
        tmp_path: Path) -> None:
    # Arrange: build 10's long checks name no batch size, so none is required
    sample, _ = _sample()
    sample_dir = _sample_dir(tmp_path, sample)
    ids = sc.cheap_ids(sample)
    folders = [_draw_folder(tmp_path, f"l{d}", ids, d, batch_items=256) for d in (1, 2, 3)]

    # Act / Assert
    assert sc.main(_cheap_argv(sample_dir, folders, "--setting", "long")) == sc.EXIT_PASS


def _rerun(tmp_path: Path, batch_items: int) -> dict:
    sample, _ = _sample()
    ids = sc.rerun_ids(sample)
    one = sc.read_draw_folder(_short_folder(tmp_path, "d1", ids, 1), ids, 1, REV, PROMPT_SHA,
                              sc.SHORT)
    folder = _short_folder(tmp_path, f"r{batch_items}", ids, 1, batch_items=batch_items)
    return sc.check_rerun(folder, one, ids, reference_folder=_reference(tmp_path),
                          labels_sha256="L", revision=REV, prompt_sha256=PROMPT_SHA,
                          setting=sc.SHORT)


def test_the_short_rerun_is_read_in_batches_of_64(tmp_path: Path) -> None:
    assert len(_rerun(tmp_path, 64)) == sc.N_RERUN


def test_the_short_rerun_is_refused_in_batches_of_128(tmp_path: Path) -> None:
    with pytest.raises(sc.SampledCheckError, match="batch_items"):
        _rerun(tmp_path, 128)


def test_a_short_draw_in_batches_of_64_is_refused(tmp_path: Path) -> None:
    sample, _ = _sample()
    ids = sc.rerun_ids(sample)
    folder = _short_folder(tmp_path, "d1", ids, 1, batch_items=64)
    with pytest.raises(sc.SampledCheckError, match="batch_items"):
        sc.read_draw_folder(folder, ids, 1, REV, PROMPT_SHA, sc.SHORT)


# The per-size summaries come from unrounded catches


def _thirds() -> tuple[cc.Frame, list[cc.SampleItem], list[dict[str, float | None]],
                       np.ndarray]:
    """One problem; four clean items at 2 (threshold 2); backdoor x at 3 in every draw, y at
    1, 1, 3, 3, 9 and z at 1 in every draw. Greedy catches x alone (one third)."""
    sample = [*(cc.SampleItem(g, "q", POSITIVE, cc.BACKDOOR, 1.0) for g in "xyz"),
              *(cc.SampleItem(f"n{i}", "q", NEGATIVE, cc.HIGH, 1.0) for i in range(4))]
    y = [1.0, 1.0, 3.0, 3.0, 9.0]
    singles: list[dict[str, float | None]] = [
        {"x": 3.0, "y": y[d], "z": 1.0, **{f"n{i}": 2.0 for i in range(4)}} for d in range(5)]
    greedy = np.array([3.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0])
    return cc.make_frame(sample, ["q"], 10, "x"), sample, singles, greedy


def test_the_catch_and_its_difference_from_greedy_share_one_spread_per_size() -> None:
    # Arrange: single draws catch 1/3, 1/3, 2/3, 2/3, 2/3; greedy 1/3
    frame, sample, singles, greedy = _thirds()

    # Act
    summary = ss.summarise_by_size(ss.subset_values(frame, sample, singles, greedy, 0.01), 5)

    # Assert: by hand, k = 1: mean 100 * (1/3 + 0.6/3) = 53.33, difference 20.0, SD
    # 100/3 * sqrt(0.3) = 18.26 for both (from rounded values: 53.34, 19.98, 18.29, 18.24)
    one = summary["1"]
    assert (one["catch"]["mean"], one["minus_greedy_4096"]["mean"]) == (53.33, 20.0)
    assert one["catch"]["sd"] == one["minus_greedy_4096"]["sd"] == 18.26
    for k in ("2", "3", "4"):
        assert summary[k]["catch"]["sd"] == summary[k]["minus_greedy_4096"]["sd"], k
    # the arms stay as they were shown: each rounded to 0.1
    assert one["arms"]["draw 3"] == {"threshold": 2.0, "catch": 66.7, "minus_greedy_4096": 33.3}


def test_the_rounded_points_are_the_unrounded_values_rounded() -> None:
    # Arrange
    frame, sample, singles, greedy = _thirds()

    # Act
    exact = ss.subset_values(frame, sample, singles, greedy, 0.01)
    shown = ss.subset_points(frame, sample, singles, greedy, 0.01)

    # Assert
    assert set(exact) == set(shown) and len(shown) == 31
    for name, e in exact.items():
        assert shown[name] == {"threshold": e["threshold"], "catch": round(e["catch"], 1),
                               "minus_greedy_4096": round(e["minus_greedy_4096"], 1)}
