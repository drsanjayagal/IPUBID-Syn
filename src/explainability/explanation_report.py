"""Explanation report container.

This module is deliberately I/O-free. It takes the per-method DataFrames
produced by the SHAP, permutation importance, and PDP modules, plus a
metadata dict, and returns an :class:`ExplanationReport`. The experiment
layer writes the report to ``results/metrics/E6_*.json`` and saves the
component tables as CSVs.

The container does not import ``shap``, ``sklearn``, or any model, so
``import src.explainability.explanation_report`` succeeds in any
environment.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import pandas as pd

__all__ = [
    "ExplanationReport",
    "build_explanation_report",
]


@dataclass
class ExplanationReport:
    """A bundle of explanation artifacts for one experiment.

    Attributes
    ----------
    estimator_name:
        Human-readable name of the fitted estimator being explained.
    dataset:
        Dataset name (as used in :mod:`src.data_generation.schema`).
    target:
        Target column name.
    task:
        ``"classification"`` or ``"regression"``.
    shap_summary:
        Output of :func:`src.explainability.shap_analysis.global_summary`.
        May be empty if SHAP was not run.
    shap_local_examples:
        Optional per-row local explanations; a dict of ``row_index ->
        [ {feature, shap_value, ...}, ... ]``.
    permutation_importance:
        Output of :func:`src.explainability.permutation_importance.aggregate_across_folds`
        or of :func:`permutation_importance_table` on a single fold.
    partial_dependence:
        Output of :func:`src.explainability.partial_dependence.compute_partial_dependence`.
    metadata:
        Free-form dict; typically includes seed, config hash, timestamp,
        package versions, run ID.
    """

    estimator_name: str
    dataset: str
    target: str
    task: str
    shap_summary: pd.DataFrame = field(default_factory=pd.DataFrame)
    shap_local_examples: dict[Any, list[dict[str, Any]]] = field(default_factory=dict)
    permutation_importance: pd.DataFrame = field(default_factory=pd.DataFrame)
    partial_dependence: pd.DataFrame = field(default_factory=pd.DataFrame)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dict of the full report.

        DataFrames are converted to lists of records; dicts whose keys are
        not JSON-serializable have their keys stringified. Non-JSON-native
        scalar values are coerced by :func:`json.dumps` downstream, so this
        method does not need to do so itself.
        """
        return {
            "estimator_name": self.estimator_name,
            "dataset": self.dataset,
            "target": self.target,
            "task": self.task,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "shap_summary": _df_records(self.shap_summary),
            "shap_local_examples": {
                str(k): v for k, v in self.shap_local_examples.items()
            },
            "permutation_importance": _df_records(self.permutation_importance),
            "partial_dependence": _df_records(self.partial_dependence),
            "metadata": _coerce_metadata(self.metadata),
        }


def _df_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    if df is None or df.empty:
        return []
    # Convert NaN to None so that json.dump(..., allow_nan=False) succeeds.
    clean = df.where(pd.notna(df), None)
    return clean.to_dict(orient="records")


def _coerce_metadata(meta: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in meta.items():
        if isinstance(v, dict):
            out[str(k)] = _coerce_metadata(v)
        elif isinstance(v, (list, tuple)):
            out[str(k)] = [
                _coerce_metadata(x) if isinstance(x, dict) else _scalar(x) for x in v
            ]
        else:
            out[str(k)] = _scalar(v)
    return out


def _scalar(v: Any) -> Any:
    if isinstance(v, (str, int, float, bool)) or v is None:
        return v
    return str(v)


def build_explanation_report(
    *,
    estimator_name: str,
    dataset: str,
    target: str,
    task: str,
    shap_summary: pd.DataFrame | None = None,
    shap_local_examples: dict[Any, list[dict[str, Any]]] | None = None,
    permutation_importance: pd.DataFrame | None = None,
    partial_dependence: pd.DataFrame | None = None,
    metadata: dict[str, Any] | None = None,
) -> ExplanationReport:
    """Construct an :class:`ExplanationReport` from the given components.

    All components are optional. The report is returned even if some
    components are absent; this lets an experiment that ran only SHAP
    produce a valid report.
    """
    if task not in {"classification", "regression"}:
        raise ValueError(
            f"task must be 'classification' or 'regression', got {task!r}."
        )
    return ExplanationReport(
        estimator_name=estimator_name,
        dataset=dataset,
        target=target,
        task=task,
        shap_summary=shap_summary if shap_summary is not None else pd.DataFrame(),
        shap_local_examples=dict(shap_local_examples) if shap_local_examples else {},
        permutation_importance=(
            permutation_importance
            if permutation_importance is not None
            else pd.DataFrame()
        ),
        partial_dependence=(
            partial_dependence
            if partial_dependence is not None
            else pd.DataFrame()
        ),
        metadata=dict(metadata) if metadata else {},
    )