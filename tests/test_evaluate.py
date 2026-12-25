from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ccpp import (
    cluster_bootstrap,
    local_slope,
    partial_dependence,
    percentile_interval,
    spread_nearby,
    spread_within,
)


def test_spread_within_is_the_standard_deviation_of_each_large_enough_group() -> None:
    values = pd.Series([1.0, 3.0, 10.0, 10.0, 10.0, 7.0])
    keys = pd.Series(["a", "a", "b", "b", "b", "c"])

    spread = spread_within(values, keys, min_size=2)

    assert spread.to_dict() == pytest.approx({"a": np.sqrt(2.0), "b": 0.0})
    assert "c" not in spread  # a single row has no spread
    with pytest.raises(ValueError, match="at least 2"):
        spread_within(values, keys, min_size=1)


def test_spread_nearby_uses_the_rows_with_a_close_but_different_key() -> None:
    keys = pd.Series([1.0, 1.0, 1.1, 1.1, 5.0, 5.0])
    values = pd.Series([0.0, 0.0, 2.0, 4.0, 100.0, 100.0])

    spread = spread_nearby(values, keys, width=0.2, min_size=2)

    # For key 1.0 the neighbours are the two rows at 1.1 (values 2 and 4), and the other
    # way round; key 5.0 has no neighbour within 0.2 and is left out.
    assert spread.to_dict() == pytest.approx({1.0: np.sqrt(2.0), 1.1: 0.0})
    with pytest.raises(ValueError, match="positive"):
        spread_nearby(values, keys, width=0)


def test_cluster_bootstrap_draws_whole_groups_and_is_reproducible() -> None:
    groups = pd.Series(np.repeat(np.arange(10), 3))  # ten groups of three rows
    data = pd.DataFrame({"group": groups, "value": np.arange(30.0)})

    def rows_per_group(frame: pd.DataFrame) -> np.ndarray:
        counts = frame["group"].value_counts()
        return np.array([len(frame), float((counts % 3 == 0).all())])

    results = cluster_bootstrap(data, groups, rows_per_group, n_resamples=50, seed=1)

    assert results.shape == (50, 2)
    assert (results[:, 0] == 30).all()  # as many groups drawn as there are
    assert (results[:, 1] == 1).all()  # and never part of a group
    again = cluster_bootstrap(data, groups, rows_per_group, n_resamples=50, seed=1)
    np.testing.assert_array_equal(results, again)


def test_cluster_bootstrap_of_the_mean_varies_around_the_mean() -> None:
    groups = pd.Series(np.repeat(np.arange(40), 5))
    data = pd.DataFrame({"value": np.repeat(np.arange(40.0), 5)})

    means = cluster_bootstrap(
        data, groups, lambda frame: float(frame["value"].mean()), n_resamples=400, seed=0
    )

    assert means.mean() == pytest.approx(19.5, abs=0.5)
    assert means.std() > 0
    with pytest.raises(ValueError, match="positive"):
        cluster_bootstrap(data, groups, lambda frame: 0.0, n_resamples=0, seed=0)


def test_percentile_interval_works_on_each_column() -> None:
    samples = np.column_stack([np.arange(101.0), np.arange(101.0) * 2])

    low, high = percentile_interval(samples, confidence=0.9)

    np.testing.assert_allclose(low, [5.0, 10.0])
    np.testing.assert_allclose(high, [95.0, 190.0])
    with pytest.raises(ValueError, match="between 0 and 1"):
        percentile_interval(samples, confidence=1.0)


def test_partial_dependence_and_local_slope_of_known_functions() -> None:
    X = pd.DataFrame({"a": [0.0, 1.0, 2.0], "b": [1.0, 2.0, 6.0]})

    def linear(frame: pd.DataFrame) -> np.ndarray:
        return np.asarray(3 * frame["a"] - 2 * frame["b"])

    def square(frame: pd.DataFrame) -> np.ndarray:
        return np.asarray(frame["a"] ** 2 + frame["b"])

    # With a set to 1 for every row, the average of 3 - 2b is 3 - 2 * mean(b) = -3.
    np.testing.assert_allclose(partial_dependence(linear, X, "a", [1.0]), [-3.0])
    np.testing.assert_allclose(local_slope(linear, X, "a", [0.0, 5.0]), [3.0, 3.0])
    np.testing.assert_allclose(local_slope(linear, X, "b", [0.0]), [-2.0])
    # A central difference is exact for a parabola: the slope of a² at t is 2t.
    np.testing.assert_allclose(local_slope(square, X, "a", [-1.0, 2.0], step=0.25), [-2.0, 4.0])
    assert list(X["a"]) == [0.0, 1.0, 2.0]  # the input is not modified
    with pytest.raises(ValueError, match="positive"):
        local_slope(linear, X, "a", [0.0], step=0)
