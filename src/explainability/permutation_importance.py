"""Permutation importance with explicit fold aggregation.

Nothing in this module pre-subsamples. The caller is expected to pass an
already-bounded ``X`` and ``y`` (typically a held-out fold of at most a few
thousand rows), because permutation importance requires ``n_repeats * n_features``
re-fits of the scoring function. In E6 the experiment layer caps the evaluation
subsample at ``experiment_config.yaml -> permutation.n_samples`` (default 2,000).

Fold aggregation
----------------
:func:`aggregate_across_folds` takes a list of per-fold tables produced by
:func:`permutation_importance_table` and returns one table with mean and std
of the importance score across folds. It does not re-fit; it only aggregates.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

__all__ = [
    "permutation_importance_table",
    "aggregate_across_folds",
]


_DEFAULT_SCORING: dict[str, str] = {
    "classification": "roc_auc",
    "regression": "neg_root_mean_squared_error",
}


def permutation_importance_table(
    estimator,
    X: pd.DataFrame,
    y: pd.Series,
    *,
    task: str,
    scoring: str | None = None,
    n_repeats: int = 10,
    random_state: int | None = None,
    feature_names: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Return a tidy permutation importance DataFrame.

    Parameters
    ----------
    estimator:
        Fitted estimator.
    X:
        Evaluation features. Must be numeric (``build_feature_matrix``
        already guarantees this).
    y:
        Evaluation target.
    task:
        ``"classification"`` or ``"regression"``.
    scoring:
        sklearn scoring name. Defaults are ``"roc_auc"`` for classification
        and ``"neg_root_mean_squared_error"`` for regression.
    n_repeats:
        Number of permutation repeats. Default 10.
    random_state:
        Seed for the permutation. The caller derives this from
        :mod:`src.utils.seed_utils`; nothing here generates one.
    feature_names:
        Override column names. Defaults to ``X.columns``.

    Returns
    -------
    DataFrame with columns:

    - ``feature``
    - ``mean_importance``
    - ``std_importance``
    - ``n_repeats``
    - ``scoring``
    - ``task``

    Sorted by ``mean_importance`` descending.
    """
    if task not in {"classification", "regression"}:
        raise ValueError(f"task must be 'classification' or 'regression', got {task!r}.")
    if not isinstance(X, pd.DataFrame):
        raise TypeError("X must be a DataFrame.")
    if n_repeats < 1:
        raise ValueError(f"n_repeats must be >= 1, got {n_repeats}.")
    if len(X) != len(y):
        raise ValueError(f"X has {len(X)} rows, y has {len(y)}.")

    used_scoring = scoring if scoring is not None else _DEFAULT_SCORING[task]
    result = permutation_importance(
        estimator,
        X,
        y,
        scoring=used_scoring,
        n_repeats=int(n_repeats),
        random_state=random_state,
        n_jobs=1,
    )

    names = list(feature_names) if feature_names is not None else list(X.columns)
    if len(names) != result.importances_mean.shape[0]:
        raise ValueError(
            f"feature_names has {len(names)} entries, importance matrix has "
            f"{result.importances_mean.shape[0]}."
        )

    df = pd.DataFrame(
        {
            "feature": names,
            "mean_importance": result.importances_mean,
            "std_importance": result.importances_std,
            "n_repeats": int(n_repeats),
            "scoring": used_scoring,
            "task": task,
        }
    )
    return df.sort_values("mean_importance", ascending=False).reset_index(drop=True)


def aggregate_across_folds(fold_tables: Sequence[pd.DataFrame]) -> pd.DataFrame:
    """Aggregate per-fold permutation importance tables.

    Parameters
    ----------
    fold_tables:
        Sequence of DataFrames produced by
        :func:`permutation_importance_table`. All must have the same
        ``feature`` set (order may differ; it is sorted by first table).

    Returns
    -------
    DataFrame with columns ``feature``, ``mean_importance``,
    ``std_importance``, ``fold_mean_std``, ``n_folds``, sorted by
    ``mean_importance`` descending. ``fold_mean_std`` is the standard
    deviation of fold-level mean importance values, which captures
    cross-fold stability in addition to the within-fold permutation std.
    """
    if not fold_tables:
        raise ValueError("fold_tables must be non-empty.")

    reference = fold_tables[0]
    expected_features = set(reference["feature"].tolist())
    for i, table in enumerate(fold_tables):
        if "feature" not in table.columns or "mean_importance" not in table.columns:
            raise ValueError(f"fold table {i} missing required columns.")
        table_features = set(table["feature"].tolist())
        if table_features != expected_features:
            raise ValueError(
                f"fold table {i} feature set differs from fold 0. "
                f"Missing: {sorted(expected_features - table_features)}, "
                f"extra: {sorted(table_features - expected_features)}."
            )

    stacked = []
    for i, table in enumerate(fold_tables):
        t = table.set_index("feature")[["mean_importance"]].copy()
        t["fold"] = i
        stacked.append(t.reset_index())
    combined = pd.concat(stacked, ignore_index=True)

    grouped = combined.groupby("feature", as_index=False).agg(
        mean_importance=("mean_importance", "mean"),
        fold_mean_std=("mean_importance", "std"),
        n_folds=("fold", "nunique"),
    )

    # Also report the average within-fold std across tables.
    within = pd.concat(
        [t.set_index("feature")["std_importance"].rename(f"fold_{i}")
         for i, t in enumerate(fold_tables)],
        axis=1,
    )
    within_std = within.mean(axis=1).rename("std_importance").reset_index()
    grouped = grouped.merge(within_std, on="feature", how="left")
    grouped["std_importance"] = grouped["std_importance"].fillna(0.0)
    grouped["fold_mean_std"] = grouped["fold_mean_std"].fillna(0.0)

    return grouped[
        ["feature", "mean_importance", "std_importance", "fold_mean_std", "n_folds"]
    ].sort_values("mean_importance", ascending=False).reset_index(drop=True)