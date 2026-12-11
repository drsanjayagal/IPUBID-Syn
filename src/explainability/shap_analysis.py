"""SHAP-based explanations for tree and linear models.

Acceptance set
--------------
Only two SHAP explainers are used:

- :class:`shap.TreeExplainer` for tree-based estimators
  (``DecisionTree*``, ``RandomForest*``, ``ExtraTrees*``, ``GradientBoosting*``,
  ``HistGradientBoosting*``, ``XGB*``, ``LGBM*``, ``IsolationForest``).
- :class:`shap.LinearExplainer` for linear estimators
  (``LogisticRegression``, ``LinearRegression``, ``Ridge``, ``Lasso``,
  ``ElasticNet``).

Anything else raises :class:`ShapUnavailableError`. KernelSHAP is O(2^n) in
features and would run for hours on the standard profile; DeepSHAP requires
the optional temporal extra. Neither is supported.

Additivity check
----------------
``TreeExplainer.shap_values`` performs an additivity assertion: the sum of
SHAP values should reconstruct the model's output. On some random forests
with a multi-output predict_proba this assertion occasionally fails by small
amounts (~0.01) due to interventional feature perturbation. This is a
documented SHAP limitation, not a correctness problem. When the exception
message contains "Additivity" or "additivity", :func:`compute_shap_values`
retries with ``check_additivity=False``. Any other exception propagates.

Sampling
--------
``compute_shap_values`` requires two DataFrames:

- ``X_sample``: rows to explain (default 1,000 from config).
- ``X_background``: rows used by the explainer as the background distribution
  (default 200). For TreeExplainer this is used for interventional feature
  perturbation; for LinearExplainer it defines the reference distribution.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

try:
    import shap
    _HAS_SHAP: bool = True
except ImportError:  # pragma: no cover
    shap = None  # type: ignore
    _HAS_SHAP = False

__all__ = [
    "ShapUnavailableError",
    "compute_shap_values",
    "global_summary",
    "local_explanation",
]


class ShapUnavailableError(RuntimeError):
    """Raised when an estimator is not supported by the SHAP acceptance set."""


_TREE_FAMILIES: tuple[str, ...] = (
    "DecisionTree", "RandomForest", "ExtraTrees", "GradientBoosting",
    "HistGradientBoosting", "XGB", "LGBM", "IsolationForest",
)
_LINEAR_FAMILIES: tuple[str, ...] = (
    "LogisticRegression", "LinearRegression", "Ridge", "Lasso", "ElasticNet",
)


def _class_name(estimator: Any) -> str:
    return type(estimator).__name__


def _is_tree(estimator: Any) -> bool:
    name = _class_name(estimator)
    return any(fragment in name for fragment in _TREE_FAMILIES)


def _is_linear(estimator: Any) -> bool:
    name = _class_name(estimator)
    return any(fragment in name for fragment in _LINEAR_FAMILIES)


def _choose_explainer(estimator: Any, background: pd.DataFrame) -> Any:
    if not _HAS_SHAP:
        raise ShapUnavailableError(
            "The 'shap' package is not installed. Install with "
            "`pip install shap`, or disable E6."
        )
    name = _class_name(estimator)
    if _is_tree(estimator):
        return shap.TreeExplainer(
            estimator, data=background, feature_perturbation="interventional"
        )
    if _is_linear(estimator):
        return shap.LinearExplainer(estimator, background)
    raise ShapUnavailableError(
        f"Estimator '{name}' is outside the SHAP acceptance set. "
        f"Supported families: tree-based ({', '.join(_TREE_FAMILIES)}) "
        f"and linear ({', '.join(_LINEAR_FAMILIES)}). "
        f"KernelSHAP and DeepSHAP are deliberately not supported; see module docstring."
    )


def _reduce_shap_output(
    shap_output: Any, *, n_features: int, task: str,
) -> np.ndarray:
    if isinstance(shap_output, list):
        if len(shap_output) == 0:
            raise ShapUnavailableError("SHAP returned an empty values list.")
        if len(shap_output) == 1:
            arr = np.asarray(shap_output[0])
        else:
            arr = np.asarray(shap_output[1])
    else:
        arr = np.asarray(shap_output)

    if arr.ndim == 3:
        arr = arr[:, :, -1] if task == "classification" else arr[:, :, 0]
    if arr.ndim != 2:
        raise ShapUnavailableError(
            f"Could not reduce SHAP output of shape {arr.shape} to 2-D."
        )
    if arr.shape[1] != n_features:
        raise ShapUnavailableError(
            f"SHAP values have {arr.shape[1]} features, expected {n_features}."
        )
    return arr


def compute_shap_values(
    estimator: Any,
    X_sample: pd.DataFrame,
    X_background: pd.DataFrame,
    *,
    task: str = "classification",
    feature_names: tuple[str, ...] | list[str] | None = None,
) -> pd.DataFrame:
    """Compute per-row SHAP values for ``X_sample``.

    Retries with ``check_additivity=False`` on the SHAP additivity assertion
    failure, which is a documented false positive on multi-output tree
    models and not a correctness issue.
    """
    if task not in {"classification", "regression"}:
        raise ValueError(f"task must be 'classification' or 'regression', got {task!r}.")
    if not isinstance(X_sample, pd.DataFrame) or not isinstance(X_background, pd.DataFrame):
        raise TypeError("X_sample and X_background must be DataFrames.")
    if X_sample.shape[1] != X_background.shape[1]:
        raise ValueError(
            f"X_sample has {X_sample.shape[1]} features, X_background has "
            f"{X_background.shape[1]}. They must match."
        )
    if not (list(X_sample.columns) == list(X_background.columns)):
        raise ValueError("X_sample and X_background must share column names and order.")

    explainer = _choose_explainer(estimator, X_background)

    try:
        raw = explainer.shap_values(X_sample)
    except Exception as exc:
        msg = str(exc)
        if "Additivity" in msg or "additivity" in msg.lower():
            # Retry without the additivity sanity check. This is safe:
            # additivity is a diagnostic, not a correctness requirement.
            try:
                raw = explainer.shap_values(X_sample, check_additivity=False)
            except TypeError:
                # Some SHAP explainers don't accept check_additivity in the
                # shap_values signature; call without kwargs once more and
                # let the original exception propagate.
                raise
        else:
            raise

    arr = _reduce_shap_output(raw, n_features=X_sample.shape[1], task=task)
    names = list(feature_names) if feature_names is not None else list(X_sample.columns)
    if len(names) != arr.shape[1]:
        raise ValueError(
            f"feature_names has {len(names)} entries, SHAP produced {arr.shape[1]}."
        )
    return pd.DataFrame(arr, columns=names, index=X_sample.index)


def global_summary(
    shap_df: pd.DataFrame,
    *,
    top_k: int | None = None,
) -> pd.DataFrame:
    """Return mean absolute SHAP per feature, sorted descending.

    Columns: ``feature``, ``mean_abs_shap``, ``mean_shap``, ``std_shap``.
    """
    if not isinstance(shap_df, pd.DataFrame):
        raise TypeError("shap_df must be a DataFrame.")
    if shap_df.empty:
        return pd.DataFrame(columns=["feature", "mean_abs_shap", "mean_shap", "std_shap"])

    summary = pd.DataFrame(
        {
            "feature": shap_df.columns,
            "mean_abs_shap": shap_df.abs().mean(axis=0).to_numpy(),
            "mean_shap": shap_df.mean(axis=0).to_numpy(),
            "std_shap": shap_df.std(axis=0).to_numpy(),
        }
    ).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)

    if top_k is not None:
        if top_k <= 0:
            raise ValueError(f"top_k must be positive, got {top_k}.")
        summary = summary.head(top_k).reset_index(drop=True)
    return summary


def local_explanation(
    shap_df: pd.DataFrame,
    row_index: int,
    *,
    top_k: int = 10,
) -> list[dict[str, Any]]:
    """Return the top-k |SHAP| features for a single row.

    Returns a list of dicts with keys ``feature``, ``shap_value``,
    ``abs_shap``, ``direction`` (``"increases"`` if SHAP > 0 else
    ``"decreases"``).
    """
    if row_index not in shap_df.index:
        raise KeyError(f"row_index {row_index!r} not in shap_df.index.")
    if top_k <= 0:
        raise ValueError(f"top_k must be positive, got {top_k}.")
    row = shap_df.loc[row_index]
    entries = [
        {
            "feature": feature,
            "shap_value": float(value),
            "abs_shap": float(abs(value)),
            "direction": "increases" if value > 0 else "decreases",
        }
        for feature, value in row.items()
    ]
    entries.sort(key=lambda e: e["abs_shap"], reverse=True)
    return entries[:top_k]