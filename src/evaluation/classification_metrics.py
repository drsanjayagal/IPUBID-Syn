"""Binary classification metrics with explicit degenerate-case handling.

All metrics that are undefined under a degenerate input (single-class y,
no positives, no negatives) return ``float("nan")`` rather than raising or
returning a misleading value. The returned dict includes a
``degenerate_reason`` key describing any such condition, so the experiment
layer can record why a metric is missing.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)

__all__ = [
    "classification_metrics",
    "confusion_matrix_frame",
    "calibration_curve_table",
]


def _safe(fn, *args, **kwargs) -> float:
    try:
        value = fn(*args, **kwargs)
        return float(value) if np.isscalar(value) else float("nan")
    except (ValueError, ZeroDivisionError):
        return float("nan")


def classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray | None = None,
) -> dict[str, Any]:
    """Return a dict of binary classification metrics.

    Parameters
    ----------
    y_true, y_pred:
        Binary 0/1 arrays of the same length. ``y_pred`` is the hard
        prediction (thresholded probability or argmax).
    y_prob:
        Optional predicted probability of class 1. Required for ROC-AUC,
        PR-AUC, Brier, and log-loss.

    Returns
    -------
    Dict with keys:

    - ``n``, ``n_positive``, ``positive_rate``
    - ``accuracy``, ``precision``, ``recall``, ``f1``, ``mcc``
    - ``roc_auc``, ``pr_auc``, ``brier``, ``log_loss`` (NaN if no y_prob)
    - ``tn``, ``fp``, ``fn``, ``tp``
    - ``degenerate_reason`` — empty string if all metrics are defined,
      otherwise a short explanation.
    """
    y_t = np.asarray(y_true, dtype=int).reshape(-1)
    y_p = np.asarray(y_pred, dtype=int).reshape(-1)
    if y_t.shape != y_p.shape:
        raise ValueError(f"y_true and y_pred shapes differ: {y_t.shape} vs {y_p.shape}.")

    n = int(y_t.size)
    n_pos = int(y_t.sum())
    reason_parts: list[str] = []
    if n == 0:
        reason_parts.append("no rows")
    if n_pos == 0:
        reason_parts.append("no positives")
    if n > 0 and n_pos == n:
        reason_parts.append("no negatives")

    cm = confusion_matrix(y_t, y_p, labels=[0, 1]) if n > 0 else np.zeros((2, 2), dtype=int)

    out: dict[str, Any] = {
        "n": n,
        "n_positive": n_pos,
        "positive_rate": (n_pos / n) if n else float("nan"),
        "accuracy": _safe(accuracy_score, y_t, y_p) if n > 0 else float("nan"),
        "precision": _safe(precision_score, y_t, y_p, zero_division=0) if n > 0 else float("nan"),
        "recall": _safe(recall_score, y_t, y_p, zero_division=0) if n > 0 else float("nan"),
        "f1": _safe(f1_score, y_t, y_p, zero_division=0) if n > 0 else float("nan"),
        "mcc": _safe(matthews_corrcoef, y_t, y_p) if n > 0 else float("nan"),
        "tn": int(cm[0, 0]),
        "fp": int(cm[0, 1]),
        "fn": int(cm[1, 0]),
        "tp": int(cm[1, 1]),
    }

    if y_prob is not None and n > 0:
        y_pr = np.asarray(y_prob, dtype=float).reshape(-1)
        if y_pr.shape != y_t.shape:
            raise ValueError(f"y_prob shape {y_pr.shape} differs from y_true {y_t.shape}.")
        if len(np.unique(y_t)) > 1:
            out["roc_auc"] = _safe(roc_auc_score, y_t, y_pr)
            out["pr_auc"] = _safe(average_precision_score, y_t, y_pr)
        else:
            out["roc_auc"] = float("nan")
            out["pr_auc"] = float("nan")
        out["brier"] = _safe(brier_score_loss, y_t, y_pr)
        out["log_loss"] = _safe(log_loss, y_t, np.clip(y_pr, 1e-15, 1 - 1e-15), labels=[0, 1])
    else:
        out["roc_auc"] = float("nan")
        out["pr_auc"] = float("nan")
        out["brier"] = float("nan")
        out["log_loss"] = float("nan")

    out["degenerate_reason"] = "; ".join(reason_parts)
    return out


def confusion_matrix_frame(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> pd.DataFrame:
    """Return the confusion matrix as a labelled DataFrame.

    Rows are actual classes (0, 1); columns are predicted classes (0, 1).
    """
    y_t = np.asarray(y_true, dtype=int).reshape(-1)
    y_p = np.asarray(y_pred, dtype=int).reshape(-1)
    if y_t.shape != y_p.shape:
        raise ValueError("y_true and y_pred must have the same shape.")
    cm = confusion_matrix(y_t, y_p, labels=[0, 1])
    return pd.DataFrame(
        cm,
        index=["actual_0", "actual_1"],
        columns=["predicted_0", "predicted_1"],
    )


def calibration_curve_table(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    n_bins: int = 10,
) -> pd.DataFrame:
    """Return a binned predicted-vs-observed table.

    Columns: ``bin``, ``bin_low``, ``bin_high``, ``n``, ``mean_predicted``,
    ``observed_rate``, ``gap`` (= observed - predicted).
    """
    if n_bins < 2:
        raise ValueError(f"n_bins must be >= 2, got {n_bins}.")
    y_t = np.asarray(y_true, dtype=int).reshape(-1)
    y_p = np.asarray(y_prob, dtype=float).reshape(-1)
    if y_t.shape != y_p.shape:
        raise ValueError("y_true and y_prob must have the same shape.")
    df = pd.DataFrame({"y": y_t, "p": y_p})
    df["_bin"] = pd.cut(df["p"], bins=n_bins, include_lowest=True)
    grouped = (
        df.groupby("_bin", observed=True)
        .agg(n=("y", "size"), mean_predicted=("p", "mean"), observed_rate=("y", "mean"))
        .reset_index()
    )
    intervals = grouped["_bin"].astype(object)
    grouped["bin"] = range(len(grouped))
    grouped["bin_low"] = [iv.left if hasattr(iv, "left") else np.nan for iv in intervals]
    grouped["bin_high"] = [iv.right if hasattr(iv, "right") else np.nan for iv in intervals]
    grouped["gap"] = grouped["observed_rate"] - grouped["mean_predicted"]
    return grouped[["bin", "bin_low", "bin_high", "n", "mean_predicted", "observed_rate", "gap"]]