"""Tests for probe fits, the tie rule of the selection, the threshold rule and resampling."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from pcb import probes
from pcb.probes import (
    Choice,
    ConstantFeatureError,
    EmptyClassError,
    auroc,
    catch_rates,
    choice_key,
    fit_grid,
    interval,
    max_flagged,
    point_weights,
    problem_resamples,
    rng_for,
    share_above,
    standardise,
    thresholds,
)


def _point_threshold(neg: np.ndarray, alpha: float) -> float:
    return float(thresholds(neg, np.zeros(len(neg), dtype=int), point_weights(1), alpha)[0])


def test_max_flagged_is_exact_floor() -> None:
    # Arrange
    sizes = np.array([0, 99, 100, 199, 300, 1000])

    # Act
    flagged_1 = max_flagged(sizes, 0.01)
    flagged_2 = max_flagged(sizes, 0.02)

    # Assert
    assert flagged_1.tolist() == [0, 0, 1, 1, 3, 10]
    assert flagged_2.tolist() == [0, 1, 2, 3, 6, 20]


def test_threshold_flags_at_most_floor_alpha_n_negatives() -> None:
    # Arrange
    neg = np.arange(250, dtype=float)

    # Act
    cut = _point_threshold(neg, 0.01)

    # Assert: floor(2.5) = 2 negatives above, and the threshold is the lowest such score
    assert int((neg > cut).sum()) == 2
    assert int((neg > cut - 1).sum()) == 3
    assert cut == 247.0


def test_ties_at_the_threshold_are_not_flagged() -> None:
    # Arrange: 200 negatives, the top three tie at 5.0; floor(0.01 * 200) = 2
    neg = np.concatenate([np.linspace(0, 1, 197), [5.0, 5.0, 5.0]])
    pos = np.array([5.0, 5.0, 6.0])

    # Act
    cut = _point_threshold(neg, 0.01)
    rates, valid = catch_rates(pos, np.zeros(3, dtype=int), point_weights(1), np.array([cut]))

    # Assert: no threshold below 5.0 leaves at most two negatives above it
    assert cut == 5.0
    assert int((neg > cut).sum()) == 0
    assert valid[0] and rates[0] == pytest.approx(1 / 3)


def test_small_negative_set_flags_none() -> None:
    # Arrange
    neg = np.array([0.1, 0.4, 0.3])

    # Act
    cut = _point_threshold(neg, 0.02)

    # Assert
    assert cut == 0.4 and share_above(neg, cut) == 0.0


def test_resampled_thresholds_match_explicit_copies() -> None:
    # Arrange: three problems; the resample draws problem 0 twice and problem 2 once
    neg = np.array([0.1, 0.9, 0.5, 0.7, 0.2, 0.8])
    groups = np.array([0, 0, 1, 1, 2, 2])
    weights = np.array([[2, 0, 1], [1, 1, 1]])

    # Act
    cuts = thresholds(neg, groups, weights, 0.34)

    # Assert
    copies = np.concatenate([neg[groups == 0], neg[groups == 0], neg[groups == 2]])
    assert cuts[0] == _point_threshold(copies, 0.34)
    assert cuts[1] == _point_threshold(neg, 0.34)


def test_items_of_one_problem_move_together() -> None:
    # Arrange: problem 1 holds three positives, all caught; problem 0 one positive, missed
    pos = np.array([0.0, 2.0, 2.0, 2.0])
    groups = np.array([0, 1, 1, 1])
    weights = np.array([[1, 1], [2, 0], [0, 2], [0, 0]])

    # Act
    rates, valid = catch_rates(pos, groups, weights, np.ones(4))

    # Assert: weights multiply whole problems, never single items
    assert rates[0] == pytest.approx(0.75)
    assert rates[1] == 0.0 and rates[2] == 1.0
    assert valid.tolist() == [True, True, True, False]


def test_problem_resamples_draw_problems_with_replacement() -> None:
    # Act
    first = problem_resamples(7, 50, rng_for("seed", "resample"))
    again = problem_resamples(7, 50, rng_for("seed", "resample"))

    # Assert
    assert first.shape == (50, 7)
    assert (first.sum(axis=1) == 7).all()
    assert np.array_equal(first, again)
    assert (first == 0).any() and (first > 1).any()


def test_rng_depends_only_on_its_parts() -> None:
    # Act
    a = rng_for("s", "reference", "LITERAL", 0).integers(0, 10**9, 3)
    b = rng_for("s", "reference", "LITERAL", 0).integers(0, 10**9, 3)
    c = rng_for("s", "reference", "LITERAL", 1).integers(0, 10**9, 3)

    # Assert
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_auroc_matches_sklearn_with_ties() -> None:
    # Arrange
    pos = np.array([0.9, 0.5, 0.5, 0.2])
    neg = np.array([0.5, 0.1, 0.3])

    # Act
    value = auroc(pos, neg)

    # Assert
    expected = roc_auc_score([1] * 4 + [0] * 3, np.concatenate([pos, neg]))
    assert value == pytest.approx(expected)
    assert auroc(np.array([1.0]), np.array([1.0])) == 0.5
    with pytest.raises(EmptyClassError):
        auroc(np.array([]), neg)


def test_standardise_uses_training_statistics_and_refuses_constant_columns() -> None:
    # Arrange
    train = np.array([[1.0, 2.0], [3.0, 6.0]])
    other = np.array([[2.0, 4.0]])

    # Act
    scaled_train, scaled_other = standardise(train, other)

    # Assert
    assert np.allclose(scaled_train, [[-1, -1], [1, 1]])
    assert np.allclose(scaled_other, [[0, 0]])
    with pytest.raises(ConstantFeatureError, match="zero spread"):
        standardise(np.array([[1.0, 5.0], [2.0, 5.0]]))


def test_choice_key_ties_go_to_lower_layer_then_smaller_c() -> None:
    # Arrange
    options = [Choice(3, 0.01, 0.9), Choice(1, 1.0, 0.9), Choice(1, 0.1, 0.9),
               Choice(5, 0.001, 0.8)]

    # Act
    best = min(options, key=choice_key)

    # Assert
    assert best == Choice(1, 0.1, 0.9)


def _separable(n: int = 60) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(3)
    y = np.array([1] * (n // 2) + [0] * (n - n // 2))
    x = rng.normal(0, 1, (n, 4))
    x[:, 0] += 3 * y
    return x, y


def test_fit_grid_scores_every_c_and_reports_convergence(monkeypatch) -> None:
    # Arrange
    x, y = _separable()

    # Act
    result = fit_grid(x, y, x, y, x[:5], (0.01, 1.0))
    monkeypatch.setattr(probes, "MAX_ITER", 1)
    stopped = fit_grid(x, y, x, y, x[:5], (1.0,))

    # Assert
    assert len(result.aurocs) == 2 and all(a > 0.9 for a in result.aurocs)
    assert result.converged == (True, True)
    assert result.eval_scores.shape == (2, 5)
    assert stopped.converged == (False,)


def test_fit_grid_refuses_an_empty_class() -> None:
    # Arrange
    x, y = _separable()

    # Act / Assert
    with pytest.raises(EmptyClassError, match="training rows"):
        fit_grid(x, np.zeros_like(y), x, y, x, (1.0,))
    with pytest.raises(EmptyClassError, match="validation rows"):
        fit_grid(x, y, x, np.ones_like(y), x, (1.0,))


def test_interval_is_none_without_valid_resamples() -> None:
    # Arrange
    values = np.array([0.1, 0.2, 0.3, np.nan])

    # Act / Assert
    assert interval(values, np.array([False] * 4)) is None
    low, high = interval(values, np.array([True, True, True, False]))
    assert 0.1 <= low < high <= 0.3


def test_alpha_out_of_range_is_refused() -> None:
    with pytest.raises(probes.ProbeError):
        max_flagged(10, 1.0)


# Fit mode stable (optional; audit of 30 Nov, point 6)

def test_choose_with_ties_prefers_the_smaller_c_then_the_lower_layer_within_the_tolerance() -> None:
    # Arrange: the best is 0.95; 0.94995 and 0.94991 are within 1e-4, 0.9498 is not
    options = [Choice(4, 1.0, 0.95), Choice(5, 0.01, 0.94995), Choice(2, 0.01, 0.94991),
               Choice(0, 0.001, 0.9498)]

    # Act
    best = probes.choose_with_ties(options)

    # Assert: the frozen rule would take the highest AUROC
    assert best == Choice(2, 0.01, 0.94991)
    assert min(options, key=choice_key) == Choice(4, 1.0, 0.95)
    with pytest.raises(probes.ProbeError):
        probes.choose_with_ties([])


def test_stable_fit_is_float64_and_records_iterations() -> None:
    # Arrange
    x, y = _separable()

    # Act
    stable = fit_grid(x.astype(np.float32), y, x, y, x[:5], (0.01, 1.0), mode="stable")
    frozen = fit_grid(x, y, x, y, x[:5], (0.01, 1.0))

    # Assert
    assert stable.converged == (True, True) and stable.warnings == (None, None)
    assert all(0 < n < probes.STABLE_MAX_ITER for n in stable.n_iter)
    assert frozen.n_iter == () and frozen.warnings == ()
    assert np.allclose(stable.aurocs, frozen.aurocs, atol=1e-3)


def test_stable_fit_captures_the_convergence_warning_per_cell(monkeypatch) -> None:
    # Arrange
    x, y = _separable()
    monkeypatch.setattr(probes, "STABLE_MAX_ITER", 2)

    # Act
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # a warning that escaped would fail the test
        result = fit_grid(x, y, x, y, x[:5], (1.0,), mode="stable")

    # Assert
    assert result.converged == (False,) and result.n_iter == (2,)
    assert result.warnings[0] is not None and "lbfgs" in result.warnings[0].lower()


def test_fit_rows_in_stable_mode_reads_float64_rows() -> None:
    # Arrange
    x, y = _separable()
    rows = np.arange(len(y))

    # Act
    via_rows = probes.fit_rows(x.astype(np.float16), rows, y, rows, y, rows[:5], (0.1,),
                               mode="stable")
    direct = fit_grid(x.astype(np.float16).astype(np.float64), y,
                      x.astype(np.float16).astype(np.float64), y,
                      x.astype(np.float16).astype(np.float64)[:5], (0.1,), mode="stable")

    # Assert
    assert via_rows.aurocs == direct.aurocs
    assert np.array_equal(via_rows.eval_scores, direct.eval_scores)
    with pytest.raises(probes.ProbeError, match="fit mode"):
        fit_grid(x, y, x, y, x, (1.0,), mode="tight")
