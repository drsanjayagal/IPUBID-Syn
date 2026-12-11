"""Paired statistical tests with multiple-testing correction.

Design decisions
----------------
- **Wilcoxon signed-rank** is used for paired continuous metrics (RMSE,
  ROC-AUC, F1 across folds). It is non-parametric and appropriate for the
  small-to-moderate fold counts in this project (5-20 per model).
- **McNemar's test** is used for paired binary predictions. It uses the
  exact binomial form when the number of discordant pairs is below 25,
  and the chi-square approximation above that.
- **Holm correction** (step-down Bonferroni) is applied to all p-values in
  a paired test table before any conclusion is drawn.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy import stats

__all__ = [
    "wilcoxon_paired",
    "mcnemar_test",
    "holm_correction",
    "paired_test_table",
]


def wilcoxon_paired(
    a: np.ndarray,
    b: np.ndarray,
    *,
    alternative: str = "two-sided",
) -> dict[str, Any]:
    """Paired Wilcoxon signed-rank test.

    Returns a dict with ``statistic``, ``pvalue``, ``n_pairs``, ``n_zero``,
    ``alternative``. Rows where ``a`` or ``b`` is NaN are dropped pairwise.
    """
    if alternative not in ("two-sided", "less", "greater"):
        raise ValueError(
            f"alternative must be two-sided/less/greater, got {alternative!r}."
        )
    a_arr = np.asarray(a, dtype=float).reshape(-1)
    b_arr = np.asarray(b, dtype=float).reshape(-1)
    if a_arr.shape != b_arr.shape:
        raise ValueError("a and b must have the same length.")
    mask = np.isfinite(a_arr) & np.isfinite(b_arr)
    a_v = a_arr[mask]
    b_v = b_arr[mask]
    n_pairs = int(a_v.size)
    n_zero = int(np.sum(a_v == b_v))
    if n_pairs == 0:
        return {
            "statistic": float("nan"),
            "pvalue": float("nan"),
            "n_pairs": 0,
            "n_zero": 0,
            "alternative": alternative,
        }
    try:
        result = stats.wilcoxon(
            a_v, b_v, alternative=alternative, zero_method="wilcox"
        )
        return {
            "statistic": float(result.statistic),
            "pvalue": float(result.pvalue),
            "n_pairs": n_pairs,
            "n_zero": n_zero,
            "alternative": alternative,
        }
    except ValueError:
        return {
            "statistic": float("nan"),
            "pvalue": float("nan"),
            "n_pairs": n_pairs,
            "n_zero": n_zero,
            "alternative": alternative,
        }


def mcnemar_test(
    y_true: np.ndarray,
    y_pred_a: np.ndarray,
    y_pred_b: np.ndarray,
    *,
    exact_threshold: int = 25,
) -> dict[str, Any]:
    """McNemar's test for paired binary predictions.

    Uses the exact binomial form when ``b + c < exact_threshold``, otherwise
    the chi-square approximation with continuity correction. Returns a dict
    with ``statistic``, ``pvalue``, ``b``, ``c``, ``n``, ``method``.

    ``b`` is the count of rows where ``a`` is correct and ``b`` is wrong;
    ``c`` is the reverse.
    """
    y = np.asarray(y_true, dtype=int).reshape(-1)
    a = np.asarray(y_pred_a, dtype=int).reshape(-1)
    b = np.asarray(y_pred_b, dtype=int).reshape(-1)
    if not (y.shape == a.shape == b.shape):
        raise ValueError("y_true, y_pred_a, y_pred_b must have the same length.")

    correct_a = (a == y)
    correct_b = (b == y)
    b_count = int(np.sum(correct_a & ~correct_b))
    c_count = int(np.sum(~correct_a & correct_b))
    n = b_count + c_count

    if n == 0:
        return {
            "statistic": 0.0,
            "pvalue": 1.0,
            "b": 0,
            "c": 0,
            "n": 0,
            "method": "no discordant pairs",
        }

    if n < exact_threshold:
        p = float(
            2.0 * stats.binom.cdf(min(b_count, c_count), n, p=0.5)
        )
        p = min(p, 1.0)
        return {
            "statistic": float(b_count),
            "pvalue": p,
            "b": b_count,
            "c": c_count,
            "n": n,
            "method": "exact",
        }

    # Chi-square with continuity correction (Edwards' form).
    stat = (abs(b_count - c_count) - 1) ** 2 / n
    p = float(1.0 - stats.chi2.cdf(stat, df=1))
    return {
        "statistic": float(stat),
        "pvalue": p,
        "b": b_count,
        "c": c_count,
        "n": n,
        "method": "chi2_continuity_corrected",
    }


def holm_correction(
    p_values: Sequence[float],
    *,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Holm-Bonferroni step-down correction.

    Returns a dict with keys ``p_values``, ``adjusted_p_values``,
    ``reject`` (list of bools), ``alpha``, ``n_tests``.
    """
    pv = np.asarray(list(p_values), dtype=float)
    n = pv.size
    if n == 0:
        return {
            "p_values": [],
            "adjusted_p_values": [],
            "reject": [],
            "alpha": alpha,
            "n_tests": 0,
        }
    order = np.argsort(pv, kind="stable")
    sorted_p = pv[order]
    adjusted_sorted = np.empty(n, dtype=float)
    running_max = 0.0
    for i in range(n):
        adj = (n - i) * sorted_p[i]
        running_max = max(running_max, adj)
        adjusted_sorted[i] = min(running_max, 1.0)
    adjusted = np.empty_like(adjusted_sorted)
    adjusted[order] = adjusted_sorted
    reject = adjusted < alpha
    return {
        "p_values": pv.tolist(),
        "adjusted_p_values": adjusted.tolist(),
        "reject": reject.tolist(),
        "alpha": float(alpha),
        "n_tests": int(n),
    }


def paired_test_table(
    fold_metrics: pd.DataFrame,
    *,
    reference_model: str,
    metric_cols: list[str],
    model_col: str = "model",
    split_col: str | None = "split",
    fold_col: str = "fold",
    seed_col: str = "seed",
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Run Wilcoxon paired tests of each model against the reference.

    Parameters
    ----------
    fold_metrics:
        Any experiment's ``fold_metrics.csv``.
    reference_model:
        Model name to compare every other model against.
    metric_cols:
        Metric columns to test. Missing ones are silently skipped.
    model_col, split_col, fold_col, seed_col:
        Column names for grouping.
    alpha:
        Holm-correction threshold.

    Returns
    -------
    DataFrame with columns ``metric``, ``comparison``, ``n_pairs``,
    ``reference_mean``, ``comparison_mean``, ``statistic``, ``p_raw``,
    ``p_holm``, ``reject_holm``. One row per (metric, comparison model).
    """
    for col in (model_col, fold_col):
        if col not in fold_metrics.columns:
            raise KeyError(f"fold_metrics missing required column '{col}'.")

    available_metrics = [m for m in metric_cols if m in fold_metrics.columns]
    if not available_metrics:
        return pd.DataFrame(
            columns=[
                "metric", "comparison", "n_pairs",
                "reference_mean", "comparison_mean",
                "statistic", "p_raw", "p_holm", "reject_holm",
            ]
        )

    split_values = (
        list(fold_metrics[split_col].dropna().unique())
        if split_col is not None and split_col in fold_metrics.columns
        else [None]
    )

    rows: list[dict[str, Any]] = []
    for split_value in split_values:
        sub = (
            fold_metrics[fold_metrics[split_col] == split_value]
            if split_value is not None
            else fold_metrics
        )
        ref_rows = sub[sub[model_col] == reference_model]
        if ref_rows.empty:
            continue
        other_models = [
            m for m in sub[model_col].dropna().unique() if m != reference_model
        ]

        # Match folds and seeds. If seed_col exists, use (fold, seed) as key.
        key_cols = [fold_col] + ([seed_col] if seed_col in sub.columns else [])
        ref_indexed = ref_rows.set_index(key_cols)

        for other in other_models:
            other_rows = sub[sub[model_col] == other]
            if other_rows.empty:
                continue
            other_indexed = other_rows.set_index(key_cols)
            common = ref_indexed.index.intersection(other_indexed.index)
            if len(common) == 0:
                continue

            for metric in available_metrics:
                ref_vals = ref_indexed.loc[common, metric].astype(float).to_numpy()
                other_vals = other_indexed.loc[common, metric].astype(float).to_numpy()
                test = wilcoxon_paired(ref_vals, other_vals)
                rows.append(
                    {
                        "metric": (
                            f"{split_value}__{metric}"
                            if split_value is not None else metric
                        ),
                        "comparison": str(other),
                        "n_pairs": int(test["n_pairs"]),
                        "reference_mean": float(np.nanmean(ref_vals)),
                        "comparison_mean": float(np.nanmean(other_vals)),
                        "statistic": test["statistic"],
                        "p_raw": test["pvalue"],
                    }
                )

    if not rows:
        return pd.DataFrame(
            columns=[
                "metric", "comparison", "n_pairs",
                "reference_mean", "comparison_mean",
                "statistic", "p_raw", "p_holm", "reject_holm",
            ]
        )

    out = pd.DataFrame(rows)

    # Holm correction is applied *per metric family* so that each metric's
    # family of comparisons is corrected independently. This matches the
    # common reporting practice for multi-model comparisons on the same
    # evaluation set.
    adjusted = np.empty(len(out), dtype=float)
    rejects = np.empty(len(out), dtype=bool)
    for metric, group in out.groupby("metric", sort=False):
        holm = holm_correction(group["p_raw"].tolist(), alpha=alpha)
        adjusted[group.index.to_numpy()] = holm["adjusted_p_values"]
        rejects[group.index.to_numpy()] = holm["reject"]
    out["p_holm"] = adjusted
    out["reject_holm"] = rejects

    return out.sort_values(["metric", "comparison"]).reset_index(drop=True)