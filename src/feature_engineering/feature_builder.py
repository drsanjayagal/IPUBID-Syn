"""Build the feature matrix for an experiment, with leakage enforcement.

Every experiment in this project obtains its ``(X, y)`` pair by calling
:func:`build_feature_matrix`. Direct column selection from a CSV is
forbidden and is caught by ``tests/test_no_leakage.py``.

Feature selection rules
-----------------------
Given a dataset name and (optional) feature groups and exclusions:

1. The schema's ``feature_columns(groups=..., exclude=...)`` returns only
   columns with role ``FEATURE`` in the requested groups, minus explicit
   exclusions. Columns with role TARGET, POST_OUTCOME, AUDIT, IDENTIFIER,
   or TIME are never returned by this method.

2. Target-aware post-outcome exclusion is applied on top. If the caller
   supplies a target column, :func:`_resolve_target_exclusions` returns
   the set of POST_OUTCOME columns that must be excluded because they are
   downstream of that target. They are removed from the feature set.

3. The target itself is removed from features if it appears (it never
   should, because role filters exclude it, but the assertion is cheap and
   catches schema changes).

4. :func:`detect_leakage` is called and its hard failures abort the build.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..data_generation.schema import (
    DATASETS,
    DatasetSpec,
    ExperimentSchemaError,
    Role,
    get_spec,
)
from ..utils.io_utils import read_csv
from .leakage_detection import (
    LeakageError,
    _resolve_target_exclusions,
    detect_leakage,
)
from .preprocessing import cast_for_sklearn

__all__ = ["FeatureMatrix", "build_feature_matrix"]


@dataclass
class FeatureMatrix:
    """Feature matrix bundle returned by :func:`build_feature_matrix`."""

    X: pd.DataFrame
    y: pd.Series | None
    feature_names: tuple[str, ...]
    target_name: str | None
    target_role: Role | None
    dataset_name: str
    n_rows: int
    metadata: dict[str, Any] = field(default_factory=dict)

    def __repr__(self) -> str:
        return (
            f"FeatureMatrix(dataset={self.dataset_name!r}, "
            f"n_rows={self.n_rows}, "
            f"n_features={len(self.feature_names)}, "
            f"target={self.target_name!r})"
        )


def _load_data(
    data: pd.DataFrame | str | Path,
) -> pd.DataFrame:
    if isinstance(data, pd.DataFrame):
        return data.copy()
    return read_csv(data)


def _resolve_target_column(
    spec: DatasetSpec,
    target: str | None,
) -> tuple[str | None, Role | None]:
    """Return ``(target_name, target_role)`` or ``(None, None)`` if no target.

    If ``target`` is ``None``:

    - If the spec has exactly one ``Role.TARGET`` column, use it.
    - Otherwise return ``(None, None)``; the caller must supply a target
      explicitly to obtain ``y``.

    If ``target`` is given:

    - The column must exist in the spec.
    - Its role must not be ``IDENTIFIER`` or ``AUDIT``.
    """
    if target is None:
        target_role_cols = spec.columns_with_role(Role.TARGET)
        if len(target_role_cols) == 1:
            return target_role_cols[0].name, Role.TARGET
        return None, None

    if not spec.has_column(target):
        raise ExperimentSchemaError(
            f"Target '{target}' is not a column of dataset '{spec.name}'."
        )
    role = spec.column(target).role
    if role in (Role.IDENTIFIER, Role.AUDIT):
        raise ExperimentSchemaError(
            f"Target '{target}' has role {role.value}; cannot predict on "
            f"identifier or audit columns."
        )
    return target, role


def build_feature_matrix(
    *,
    dataset_name: str,
    data: pd.DataFrame | str | Path,
    target: str | None = None,
    groups: tuple[str, ...] | None = None,
    exclude: tuple[str, ...] = (),
    strict_leakage: bool = True,
    cast_nullable: bool = True,
) -> FeatureMatrix:
    """Build a feature matrix for ``dataset_name``.

    Parameters
    ----------
    dataset_name:
        Key into :data:`src.data_generation.schema.DATASETS`.
    data:
        Source data — either a DataFrame or a path to a CSV file.
    target:
        Column to use as ``y``. If ``None``, uses the schema's single
        TARGET-role column if there is one, otherwise ``y`` is ``None``.
    groups:
        Restrict features to these feature groups. ``None`` means all.
    exclude:
        Additional column names to exclude (beyond role-based rules).
    strict_leakage:
        If True (default), runs :func:`detect_leakage` and raises
        :class:`LeakageError` on any hard failure. If False, records the
        leakage report in ``metadata["leakage_report"]`` but does not raise.
    cast_nullable:
        If True (default), applies :func:`cast_for_sklearn` to the returned
        ``X``. Use False only when you need to preserve nullable dtypes
        (rare; typically for debugging).

    Returns
    -------
    FeatureMatrix
    """
    spec = get_spec(dataset_name)
    df = _load_data(data)

    target_name, target_role = _resolve_target_column(spec, target)

    # Determine excluded post-outcome columns for the current target.
    post_outcome_exclusions = (
        _resolve_target_exclusions(dataset_name, target_name)
        if target_name is not None
        else frozenset()
    )

    combined_exclude = tuple(set(exclude) | set(post_outcome_exclusions))

    # Sanctioned feature selection: role-based + group-based + excluded.
    feature_names = spec.feature_columns(groups=groups, exclude=combined_exclude)

    # Defensive: the target must not appear in features.
    if target_name is not None and target_name in feature_names:
        raise ExperimentSchemaError(
            f"Target '{target_name}' unexpectedly present in feature set. "
            f"This indicates a bug in the feature builder."
        )

    # Present columns only (defensive: CSV may be partial during dev).
    missing = [c for c in feature_names if c not in df.columns]
    if missing:
        raise ExperimentSchemaError(
            f"Requested feature columns absent from data: {missing}. "
            f"Columns present: {sorted(df.columns)}."
        )

    X = df[list(feature_names)].copy()

    y: pd.Series | None = None
    if target_name is not None:
        if target_name not in df.columns:
            raise ExperimentSchemaError(
                f"Target column '{target_name}' not in data."
            )
        y = df[target_name].copy()

    metadata: dict[str, Any] = {
        "dataset": dataset_name,
        "n_rows": int(len(df)),
        "n_features": len(feature_names),
        "feature_groups": list(groups) if groups is not None else None,
        "user_exclude": list(exclude),
        "post_outcome_exclusions": sorted(post_outcome_exclusions),
        "target_name": target_name,
        "target_role": target_role.value if target_role is not None else None,
    }

    leakage_report = detect_leakage(
        dataset_name=dataset_name,
        feature_names=feature_names,
        target=target_name,
        data=df,
    )
    metadata["leakage_report"] = leakage_report.as_dict()
    if strict_leakage and not leakage_report.passed:
        raise LeakageError(
            f"Leakage detected for dataset '{dataset_name}' target "
            f"'{target_name}': {leakage_report.hard_failures}"
        )

    if cast_nullable:
        X = cast_for_sklearn(X)

    return FeatureMatrix(
        X=X,
        y=y,
        feature_names=tuple(feature_names),
        target_name=target_name,
        target_role=target_role,
        dataset_name=dataset_name,
        n_rows=int(len(df)),
        metadata=metadata,
    )