"""Feature selection methods.

All three methods:

- accept a fully-prepared ``X`` (already cast to sklearn-compatible dtypes)
- accept a ``y`` (required for the supervised methods)
- return a ``list[str]`` of the selected column names

They do not modify the input. They do not fit pipelines. The caller is
responsible for re-running the pipeline and leakage check on the selected
feature subset if the selection reduces the set materially.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif, f_regression

__all__ = [
    "variance_filter",
    "univariate_selection",
    "model_based_selection",
]


def variance_filter(
    X: pd.DataFrame,
    *,
    threshold: float = 0.0,
) -> list[str]:
    """Return column names whose variance exceeds ``threshold``.

    Constant columns (variance == 0) are always dropped when
    ``threshold >= 0``. Non-numeric columns are kept unchanged; variance
    filtering applies only to numeric columns.
    """
    if threshold < 0:
        raise ValueError(f"threshold must be >= 0, got {threshold}.")
    numeric_cols = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    non_numeric_cols = [c for c in X.columns if c not in numeric_cols]

    if not numeric_cols:
        return list(X.columns)

    variances = X[numeric_cols].var()
    keep_numeric = [c for c in numeric_cols if variances[c] > threshold]
    return keep_numeric + non_numeric_cols


def univariate_selection(
    X: pd.DataFrame,
    y: pd.Series,
    *,
    k: int | str = "all",
    task: str = "classification",
) -> list[str]:
    """Select top ``k`` features by univariate statistical test.

    Parameters
    ----------
    X:
        Feature matrix. Must be numeric (no string columns). Use
        :func:`build_feature_matrix` first, which returns a numeric matrix.
    y:
        Target. For classification, must be discrete. For regression,
        continuous.
    k:
        Number of features to keep. ``"all"`` keeps every feature
        (effectively a no-op ordering by score).
    task:
        ``"classification"`` uses :func:`f_classif`; ``"regression"`` uses
        :func:`f_regression`.
    """
    if task not in {"classification", "regression"}:
        raise ValueError(f"task must be 'classification' or 'regression', got {task!r}.")
    non_numeric = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    if non_numeric:
        raise TypeError(
            f"univariate_selection requires a fully numeric matrix. "
            f"Non-numeric columns: {non_numeric}."
        )
    score_func = f_classif if task == "classification" else f_regression
    selector = SelectKBest(score_func=score_func, k=k)
    selector.fit(X, y)
    mask = selector.get_support()
    return [col for col, keep in zip(X.columns, mask) if keep]


def model_based_selection(
    X: pd.DataFrame,
    y: pd.Series,
    *,
    task: str = "classification",
    top_n: int | None = None,
    n_estimators: int = 200,
    random_state: int = 0,
) -> list[str]:
    """Select features by importance from a tree-based model.

    Uses ``RandomForestClassifier`` (classification) or
    ``RandomForestRegressor`` (regression) fitted on the full matrix, then
    selects the top ``top_n`` features by ``feature_importances_``.

    If ``top_n`` is None, returns all features ordered by importance
    descending (still a ``list``, so any code that consumes the return
    value should treat the order as meaningful).
    """
    if task not in {"classification", "regression"}:
        raise ValueError(f"task must be 'classification' or 'regression', got {task!r}.")
    non_numeric = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    if non_numeric:
        raise TypeError(
            f"model_based_selection requires a fully numeric matrix. "
            f"Non-numeric columns: {non_numeric}."
        )

    if task == "classification":
        model = RandomForestClassifier(
            n_estimators=n_estimators, random_state=random_state, n_jobs=-1
        )
    else:
        model = RandomForestRegressor(
            n_estimators=n_estimators, random_state=random_state, n_jobs=-1
        )
    model.fit(X, y)

    importances = np.asarray(model.feature_importances_, dtype=float)
    order = np.argsort(importances)[::-1]
    ranked = [X.columns[i] for i in order]

    if top_n is not None:
        if top_n <= 0:
            raise ValueError(f"top_n must be positive, got {top_n}.")
        ranked = ranked[:top_n]
    return ranked