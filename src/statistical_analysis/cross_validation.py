"""Splitter factories and diagnostics.

This module provides a thin, named interface over sklearn splitters so that
Phase 8 tooling can construct splitters from config strings without importing
sklearn.model_selection directly. It does **not** replace the self-contained
CV logic in the experiment files (that logic is intentionally independent
so experiments can run without this package).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import (
    GroupKFold,
    GroupShuffleSplit,
    KFold,
    StratifiedKFold,
    TimeSeriesSplit,
)

__all__ = ["make_splitter", "describe_splits"]


class _SplitterWrapper:
    """Uniform ``.split(X, y=None, groups=None)`` wrapper over sklearn."""

    def __init__(self, name: str, splitter: Any, uses_groups: bool) -> None:
        self.name = name
        self._splitter = splitter
        self._uses_groups = uses_groups

    def split(self, X, y=None, groups=None):
        if self._uses_groups:
            if groups is None:
                raise ValueError(
                    f"splitter '{self.name}' requires a groups array."
                )
            return list(self._splitter.split(X, y, groups))
        return list(self._splitter.split(X, y))

    def __repr__(self) -> str:
        return f"<SplitterWrapper name={self.name!r}>"


def make_splitter(strategy: str, **kwargs: Any) -> _SplitterWrapper:
    """Return a configured splitter for the named strategy.

    Parameters
    ----------
    strategy:
        One of ``"stratified_kfold"``, ``"kfold"``, ``"time_series_split"``,
        ``"university_holdout"``, ``"group_kfold"``.
    **kwargs:
        Forwarded to the underlying sklearn splitter. Common keys:
        ``n_splits``, ``shuffle``, ``random_state``, ``test_size``.
    """
    if strategy == "stratified_kfold":
        n_splits = int(kwargs.get("n_splits", 5))
        shuffle = bool(kwargs.get("shuffle", True))
        rs = kwargs.get("random_state", 0)
        return _SplitterWrapper(
            strategy,
            StratifiedKFold(n_splits=n_splits, shuffle=shuffle, random_state=rs),
            uses_groups=False,
        )
    if strategy == "kfold":
        n_splits = int(kwargs.get("n_splits", 5))
        shuffle = bool(kwargs.get("shuffle", True))
        rs = kwargs.get("random_state", 0)
        return _SplitterWrapper(
            strategy,
            KFold(n_splits=n_splits, shuffle=shuffle, random_state=rs),
            uses_groups=False,
        )
    if strategy == "time_series_split":
        n_splits = int(kwargs.get("n_splits", 3))
        return _SplitterWrapper(
            strategy, TimeSeriesSplit(n_splits=n_splits), uses_groups=False
        )
    if strategy == "university_holdout":
        test_size = float(kwargs.get("test_size", kwargs.get("holdout_fraction", 0.20)))
        rs = kwargs.get("random_state", 0)
        return _SplitterWrapper(
            strategy,
            GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=rs),
            uses_groups=True,
        )
    if strategy == "group_kfold":
        n_splits = int(kwargs.get("n_splits", 5))
        return _SplitterWrapper(
            strategy, GroupKFold(n_splits=n_splits), uses_groups=True
        )
    raise ValueError(f"Unknown split strategy '{strategy}'.")


def describe_splits(
    name: str,
    folds: list[tuple[np.ndarray, np.ndarray]],
    n_total: int,
) -> pd.DataFrame:
    """Return a one-row-per-fold DataFrame describing train/test sizes.

    Columns: ``splitter``, ``fold``, ``n_total``, ``n_train``, ``n_test``,
    ``train_fraction``, ``test_fraction``.
    """
    if n_total <= 0:
        raise ValueError(f"n_total must be positive, got {n_total}.")
    rows: list[dict[str, Any]] = []
    for i, (train_idx, test_idx) in enumerate(folds):
        n_train = int(len(train_idx))
        n_test = int(len(test_idx))
        rows.append(
            {
                "splitter": name,
                "fold": i,
                "n_total": int(n_total),
                "n_train": n_train,
                "n_test": n_test,
                "train_fraction": n_train / n_total,
                "test_fraction": n_test / n_total,
            }
        )
    return pd.DataFrame(rows)