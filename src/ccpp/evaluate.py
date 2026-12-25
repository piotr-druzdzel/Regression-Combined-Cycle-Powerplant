"""Small, tested building blocks for the notebook.

The rows of this dataset are hours, and hours of the same day are alike. Some of these
helpers detect that structure, others respect it: an interval computed as if every hour
were independent would be too narrow.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd

Predict = Callable[[pd.DataFrame], np.ndarray]


def spread_within(values: pd.Series, keys: pd.Series, min_size: int = 5) -> pd.Series:
    """Standard deviation of ``values`` among the rows that share a key.

    One number per key held by at least ``min_size`` rows, indexed by the key.
    """
    if min_size < 2:
        raise ValueError("min_size must be at least 2")
    grouped = values.groupby(keys)
    sizes = grouped.size()
    spread: pd.Series = grouped.std()[sizes >= min_size]
    return spread


def spread_nearby(values: pd.Series, keys: pd.Series, width: float, min_size: int = 5) -> pd.Series:
    """Standard deviation of ``values`` among rows whose key is close to, but not equal to, k.

    Computed for every key k held by at least ``min_size`` rows, over the rows with a key
    within ``width`` of k, and only where there are at least ``min_size`` such rows. Set
    next to :func:`spread_within`, it tells whether rows that share a key are more alike
    than the key's value alone explains.
    """
    if width <= 0:
        raise ValueError("width must be positive")
    key_values = keys.to_numpy(dtype=float)
    data = values.to_numpy(dtype=float)
    sizes = keys.value_counts()
    spread = {}
    for key in sorted(sizes[sizes >= min_size].index):
        near = (np.abs(key_values - key) <= width) & (key_values != key)
        if near.sum() >= min_size:
            spread[key] = float(np.std(data[near], ddof=1))
    return pd.Series(spread, dtype=float)


def cluster_bootstrap(
    frame: pd.DataFrame,
    groups: pd.Series,
    statistic: Callable[[pd.DataFrame], float | np.ndarray],
    *,
    n_resamples: int,
    seed: int,
) -> np.ndarray:
    """Bootstrap ``statistic`` by drawing whole groups with replacement.

    Rows of one group (here: hours of one day) are not independent. Drawing groups rather
    than rows keeps them together, so the spread of the results reflects how many
    independent groups there really are. Returns one row per resample.
    """
    if n_resamples < 1:
        raise ValueError("n_resamples must be positive")
    rng = np.random.default_rng(seed)
    labels = groups.to_numpy()
    unique = np.unique(labels)
    rows_of = {label: np.flatnonzero(labels == label) for label in unique}
    results = []
    for _ in range(n_resamples):
        drawn = rng.choice(unique, size=len(unique), replace=True)
        rows = np.concatenate([rows_of[label] for label in drawn])
        results.append(np.asarray(statistic(frame.iloc[rows]), dtype=float))
    return np.stack(results)


def percentile_interval(
    samples: np.ndarray, confidence: float = 0.95
) -> tuple[np.ndarray, np.ndarray]:
    """Lower and upper percentile bounds of bootstrap samples, along the first axis."""
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1")
    tail = (1 - confidence) / 2 * 100
    low, high = np.percentile(samples, [tail, 100 - tail], axis=0)
    return np.asarray(low), np.asarray(high)


def partial_dependence(
    predict: Predict, X: pd.DataFrame, feature: str, grid: Sequence[float]
) -> np.ndarray:
    """The average prediction with ``feature`` set to each grid value for every row."""
    averages = []
    for value in grid:
        changed = X.copy()
        changed[feature] = value
        averages.append(float(np.mean(predict(changed))))
    return np.array(averages)


def local_slope(
    predict: Predict, X: pd.DataFrame, feature: str, grid: Sequence[float], step: float = 0.5
) -> np.ndarray:
    """Slope of the partial dependence at each grid value, by central difference.

    For a model that is additive in ``feature`` this is the change in the prediction per
    unit of the feature at that value, the same for every row.
    """
    if step <= 0:
        raise ValueError("step must be positive")
    points = np.asarray(grid, dtype=float)
    above = partial_dependence(predict, X, feature, list(points + step))
    below = partial_dependence(predict, X, feature, list(points - step))
    slopes: np.ndarray = (above - below) / (2 * step)
    return slopes
