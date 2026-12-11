"""Partial dependence (PDP) and ICE.

Caps
----
- ``grid_resolution`` is capped at :data:`MAX_GRID_RESOLUTION` (100).
- ICE returns at most :data:`MAX_ICE_ROWS` (500) rows.

Feature-index contract
----------------------
Both functions pass **integer feature indices** to sklearn, not names. The
name-to-index mapping happens in :func:`_validate_features` against the input
DataFrame. This is required because the fitted estimators in this project
were trained on numpy arrays (the output of ``ColumnTransformer.transform``)
and therefore have no ``feature_names_in_`` attribute. Passing names to
sklearn would either raise a warning or return shapes that are impossible to
predict across sklearn versions.

Shape normalization
-------------------
``partial_dependence(..., kind="average")`` returns different shapes across
sklearn versions and estimator families. ``result["average"]`` may be:

- a list of 1-D arrays of length ``grid_resolution`` (single-output regressor, normal)
- a list of 2-D arrays of shape ``(n_outputs, grid_resolution)`` (multi-output)
- a single ndarray of shape ``(n_features, n_outputs, grid_resolution)``
- occasionally a flat array of length ``grid_resolution * n_outputs``

:func:`_normalize_pdp_average` collapses every shape to a 1-D array of length
``grid_resolution`` by averaging over any extra dimensions. This is the
correct semantic for the manuscript: it reports the **mean PDP curve** across
outputs (there is only one output in our regressors, so the mean equals the
single output's PDP).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.inspection import partial_dependence

__all__ = [
    "MAX_GRID_RESOLUTION",
    "MAX_ICE_ROWS",
    "compute_partial_dependence",
    "compute_ice",
]

MAX_GRID_RESOLUTION: int = 100
MAX_ICE_ROWS: int = 500


def _validate_features(features: Sequence[str | int], X: pd.DataFrame) -> list[str]:
    """Return feature names, raising if any feature is not in ``X.columns``."""
    names: list[str] = []
    for f in features:
        if isinstance(f, int):
            if f < 0 or f >= X.shape[1]:
                raise ValueError(
                    f"feature index {f} out of range for X with {X.shape[1]} columns."
                )
            names.append(X.columns[f])
        elif isinstance(f, str):
            if f not in X.columns:
                raise KeyError(f"feature '{f}' not in X.columns.")
            names.append(f)
        else:
            raise TypeError(
                f"feature must be int or str, got {type(f).__name__}."
            )
    return names


def _normalize_pdp_average(avg: object, grid_resolution: int) -> np.ndarray:
    """Collapse any PDP average return shape to a 1-D array of length
    ``grid_resolution`` by averaging over any extra dimensions.

    Raises :class:`RuntimeError` if the array's size is not divisible by
    ``grid_resolution``, which would mean the caller asked for a feature that
    sklearn returned in an incompatible shape.
    """
    arr = np.asarray(avg, dtype=float)
    if arr.ndim == 0:
        arr = arr.reshape(1)

    while True:
        if arr.ndim == 1 and arr.shape[0] == grid_resolution:
            return arr
        if arr.ndim > 1 and arr.shape[-1] == grid_resolution:
            # Mean over all leading axes, keep last (grid) axis.
            arr = arr.mean(axis=tuple(range(arr.ndim - 1)))
            continue
        if arr.size % grid_resolution == 0:
            # Flatten and reshape to (-1, grid_resolution), mean over rows.
            arr = arr.reshape(-1, grid_resolution).mean(axis=0)
            continue
        raise RuntimeError(
            f"Cannot normalize PDP average of shape {arr.shape} "
            f"(size={arr.size}) to grid_resolution={grid_resolution}."
        )


def compute_partial_dependence(
    estimator,
    X: pd.DataFrame,
    features: Sequence[str | int],
    *,
    grid_resolution: int = 50,
    kind: str = "average",
) -> pd.DataFrame:
    """Return a tidy PDP DataFrame with columns ``feature``, ``grid_value``,
    ``pdp_value``.

    See module docstring for the feature-index and shape-normalization
    contracts.
    """
    if grid_resolution < 2:
        raise ValueError(f"grid_resolution must be >= 2, got {grid_resolution}.")
    if grid_resolution > MAX_GRID_RESOLUTION:
        raise ValueError(
            f"grid_resolution={grid_resolution} exceeds cap "
            f"{MAX_GRID_RESOLUTION}; reduce it or raise MAX_GRID_RESOLUTION."
        )
    if kind != "average":
        raise ValueError(
            f"kind must be 'average' (use compute_ice for ICE); got {kind!r}."
        )
    if not isinstance(X, pd.DataFrame):
        raise TypeError("X must be a DataFrame.")

    feature_names = _validate_features(features, X)
    feature_indices = [list(X.columns).index(name) for name in feature_names]
    X_np = X.to_numpy(dtype=float)

    result = partial_dependence(
        estimator,
        X_np,
        features=feature_indices,
        grid_resolution=int(grid_resolution),
        kind="average",
    )

    grids = result["grid_values"]
    averages = result["average"]

    if len(grids) != len(feature_names):
        raise RuntimeError(
            f"PDP returned {len(grids)} grid arrays for {len(feature_names)} "
            f"requested features."
        )

    rows: list[dict] = []
    for fname, grid, avg in zip(feature_names, grids, averages):
        grid_arr = np.asarray(grid, dtype=float).reshape(-1)
        if len(grid_arr) != grid_resolution:
            raise RuntimeError(
                f"PDP grid for '{fname}' has {len(grid_arr)} values, "
                f"expected {grid_resolution}."
            )
        avg_arr = _normalize_pdp_average(avg, grid_resolution)
        for g, v in zip(grid_arr, avg_arr):
            rows.append({"feature": fname, "grid_value": float(g), "pdp_value": float(v)})
    return pd.DataFrame(rows)


def compute_ice(
    estimator,
    X: pd.DataFrame,
    feature: str | int,
    *,
    grid_resolution: int = 50,
    max_rows: int = MAX_ICE_ROWS,
    random_state: int | None = None,
) -> pd.DataFrame:
    """Return an ICE DataFrame with columns ``row_index``, ``grid_value``,
    ``ice_value``.

    ``row_index`` refers to the positional index within the subsampled X.
    """
    if grid_resolution < 2:
        raise ValueError(f"grid_resolution must be >= 2, got {grid_resolution}.")
    if grid_resolution > MAX_GRID_RESOLUTION:
        raise ValueError(
            f"grid_resolution={grid_resolution} exceeds cap {MAX_GRID_RESOLUTION}."
        )
    if max_rows < 1:
        raise ValueError(f"max_rows must be >= 1, got {max_rows}.")
    if max_rows > MAX_ICE_ROWS:
        raise ValueError(
            f"max_rows={max_rows} exceeds cap {MAX_ICE_ROWS}. ICE produces "
            f"one curve per row; above this cap the figure becomes illegible."
        )
    if not isinstance(X, pd.DataFrame):
        raise TypeError("X must be a DataFrame.")

    feature_names = _validate_features([feature], X)
    feature_index = list(X.columns).index(feature_names[0])

    sample = X
    if len(X) > max_rows:
        rng = np.random.default_rng(random_state)
        idx = rng.choice(len(X), size=int(max_rows), replace=False)
        sample = X.iloc[np.sort(idx)]

    X_np = sample.to_numpy(dtype=float)
    result = partial_dependence(
        estimator,
        X_np,
        features=[feature_index],
        grid_resolution=int(grid_resolution),
        kind="individual",
    )

    grid = np.asarray(result["grid_values"][0], dtype=float).reshape(-1)
    individual = np.asarray(result["individual"][0], dtype=float)
    if individual.ndim != 2:
        raise RuntimeError(
            f"Unexpected ICE individual shape {individual.shape}; expected 2-D."
        )
    if individual.shape[1] != len(grid):
        raise RuntimeError(
            f"ICE shape mismatch: individual {individual.shape}, grid {len(grid)}."
        )

    n_rows = individual.shape[0]
    rows: list[dict] = []
    for r in range(n_rows):
        for g_idx, g in enumerate(grid):
            rows.append(
                {
                    "row_index": r,
                    "grid_value": float(g),
                    "ice_value": float(individual[r, g_idx]),
                }
            )
    return pd.DataFrame(rows)