"""Model comparison tables.

Contract
--------
- Input: a ``dict[str, dict[str, Any]]`` mapping model name → metric dict.
  This is the exact output shape of
  :func:`src.evaluation.classification_metrics`,
  :func:`src.evaluation.regression_metrics`, and
  :func:`src.evaluation.anomaly_metrics_at_threshold`.
- The union of metric keys is the column set. Missing metrics for a model
  are ``NaN``.
- ``metric_directions`` must name every metric to be ranked. It maps
  metric → ``"higher"`` or ``"lower"``. Metrics not in
  ``metric_directions`` are still included as columns but not ranked.
- Rank columns are named ``rank_<metric>``. Rank 1 = best. Ties are
  broken by the order of model names in the input dict (stable rank).

Phase 8 integration
-------------------
:func:`attach_confidence_intervals` joins a per-metric CI table into the
comparison. The CI table has columns ``model``, ``metric``, ``ci_low``,
``ci_high``. After joining, each ranked metric gets
``<metric>_ci_low`` and ``<metric>_ci_high`` columns for the manuscript's
confidence-interval figure (Fig 13).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

__all__ = [
    "build_comparison_table",
    "rank_models",
    "attach_confidence_intervals",
]


def _safe_float(v: Any) -> float:
    if v is None:
        return float("nan")
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def build_comparison_table(
    results: dict[str, dict[str, Any]],
    *,
    metric_directions: dict[str, str] | None = None,
    metric_order: list[str] | None = None,
) -> pd.DataFrame:
    """Build a comparison DataFrame from per-model metric dicts.

    Parameters
    ----------
    results:
        ``{model_name: {metric_name: value, ...}}``. Insertion order of the
        outer dict is preserved as the model row order.
    metric_directions:
        ``{metric: "higher" | "lower"}``. Only these metrics get rank
        columns. Must be exhaustive over the metric columns the caller wants
        ranked.
    metric_order:
        Explicit column order for metric columns in the output. If
        ``None``, the union of metric keys in first-seen order is used.

    Returns
    -------
    DataFrame with index ``model``, one column per metric, and one
    ``rank_<metric>`` column for each metric in ``metric_directions``.
    """
    if not results:
        raise ValueError("results must contain at least one model.")
    directions = metric_directions or {}
    for metric, direction in directions.items():
        if direction not in ("higher", "lower"):
            raise ValueError(
                f"metric_directions['{metric}'] must be 'higher' or 'lower', "
                f"got {direction!r}."
            )

    all_metrics: list[str] = []
    for _, metrics in results.items():
        for m in metrics:
            if m not in all_metrics:
                all_metrics.append(m)
    if metric_order is not None:
        # Ensure the caller-provided order is honoured; add any metrics that
        # were in the results but not in metric_order at the end.
        ordered: list[str] = []
        for m in metric_order:
            if m in all_metrics:
                ordered.append(m)
        for m in all_metrics:
            if m not in ordered:
                ordered.append(m)
        all_metrics = ordered

    rows = []
    for model, metrics in results.items():
        row = {"model": model}
        for m in all_metrics:
            row[m] = _safe_float(metrics.get(m))
        rows.append(row)
    df = pd.DataFrame(rows).set_index("model")

    # Add rank columns.
    for metric in directions:
        if metric not in df.columns:
            continue
        values = df[metric].to_numpy(dtype=float)
        ascending = directions[metric] == "lower"
        # NaN stays at the end of the ranking.
        ranks = _rank_with_nans(values, ascending=ascending)
        df[f"rank_{metric}"] = ranks

    return df


def _rank_with_nans(values: np.ndarray, *, ascending: bool) -> np.ndarray:
    """Return 1-based integer ranks, with NaN assigned ``n + 1`` style rank."""
    n = len(values)
    out = np.full(n, np.nan, dtype=float)
    finite_mask = np.isfinite(values)
    if not finite_mask.any():
        return out
    finite_vals = values[finite_mask]
    order = np.argsort(finite_vals, kind="stable")
    if not ascending:
        order = order[::-1]
    ranks = np.empty_like(order, dtype=float)
    # Assign ranks 1, 2, 3, ... in the sorted order.
    ranks[order] = np.arange(1, len(order) + 1, dtype=float)
    out[finite_mask] = ranks
    if not finite_mask.all():
        out[~finite_mask] = float(n + 1)
    return out


def rank_models(
    results: dict[str, dict[str, Any]],
    *,
    primary_metric: str,
    metric_directions: dict[str, str],
) -> pd.Series:
    """Return model names sorted by ``primary_metric`` best-first.

    Models with NaN ``primary_metric`` are placed last.
    """
    if primary_metric not in metric_directions:
        raise KeyError(
            f"primary_metric '{primary_metric}' missing from metric_directions."
        )
    direction = metric_directions[primary_metric]
    rows = [
        (name, _safe_float(metrics.get(primary_metric)))
        for name, metrics in results.items()
    ]
    finite = [(n, v) for n, v in rows if np.isfinite(v)]
    missing = [n for n, v in rows if not np.isfinite(v)]
    reverse = direction == "higher"
    finite.sort(key=lambda kv: kv[1], reverse=reverse)
    return pd.Series(
        [n for n, _ in finite] + missing, name="ranked_model", dtype=object
    )


def attach_confidence_intervals(
    comparison: pd.DataFrame,
    ci_table: pd.DataFrame,
) -> pd.DataFrame:
    """Join confidence intervals into a comparison table.

    Parameters
    ----------
    comparison:
        Output of :func:`build_comparison_table`. Index is model name.
    ci_table:
        Per (model, metric) confidence intervals. Must contain columns
        ``model``, ``metric``, ``ci_low``, ``ci_high``. The table may be
        produced by Phase 8's
        :func:`src.statistical_analysis.confidence_intervals.bootstrap_ci_table`.

    Returns
    -------
    A new comparison DataFrame with ``<metric>_ci_low`` and
    ``<metric>_ci_high`` columns for each metric present in ``ci_table``.
    Rows with no CI match get NaN for those columns.
    """
    required = {"model", "metric", "ci_low", "ci_high"}
    missing = required - set(ci_table.columns)
    if missing:
        raise KeyError(f"ci_table missing columns: {sorted(missing)}.")
    if ci_table.empty:
        return comparison.copy()

    # Pivot into wide form: one row per model, one pair of columns per metric.
    pivot = ci_table.pivot(index="model", columns="metric", values=["ci_low", "ci_high"])
    pivot.columns = [f"{metric}_{stat}" for stat, metric in pivot.columns]
    pivot = pivot.reset_index().set_index("model")

    # Align on the comparison's model index. Left-join semantics.
    out = comparison.join(pivot, how="left")
    return out