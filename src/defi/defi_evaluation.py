"""E5 evaluation: classification metrics and calibration.

Deliberately self-contained: this module can be tested without any dataset,
and its outputs are what the experiment layer writes to
``results/metrics/E5_*.json``. No model is imported; only arrays and
estimators passed in by the caller.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)

__all__ = [
    "classification_metrics",
    "calibration_table",
    "risk_evaluation_report",
]


def _safe_metric(fn, *args, **kwargs) -> float:
    try:
        return float(fn(*args, **kwargs))
    except (ValueError, ZeroDivisionError):
        return float("nan")


def classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray | None = None,
) -> dict[str, Any]:
    """Return a dict of standard classification metrics.

    ``y_true`` and ``y_pred`` are binary 0/1 arrays. ``y_prob``, if
    supplied, must be the predicted probability of class 1.

    ROC-AUC and PR-AUC are NaN when only one class is present.
    """
    y_true = np.asarray(y_true, dtype=int).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=int).reshape(-1)
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must have the same shape.")

    metrics: dict[str, Any] = {
        "n": int(y_true.size),
        "n_positive": int(y_true.sum()),
        "positive_rate": float(y_true.mean()) if y_true.size else float("nan"),
        "precision": _safe_metric(precision_score, y_true, y_pred, zero_division=0),
        "recall": _safe_metric(recall_score, y_true, y_pred, zero_division=0),
        "f1": _safe_metric(f1_score, y_true, y_pred, zero_division=0),
        "mcc": _safe_metric(matthews_corrcoef, y_true, y_pred),
    }

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    metrics["tn"] = int(cm[0, 0])
    metrics["fp"] = int(cm[0, 1])
    metrics["fn"] = int(cm[1, 0])
    metrics["tp"] = int(cm[1, 1])

    if y_prob is not None:
        y_prob = np.asarray(y_prob, dtype=float).reshape(-1)
        if y_prob.shape != y_true.shape:
            raise ValueError("y_prob must match y_true shape.")
        if len(np.unique(y_true)) > 1:
            metrics["roc_auc"] = _safe_metric(roc_auc_score, y_true, y_prob)
            metrics["pr_auc"] = _safe_metric(average_precision_score, y_true, y_prob)
        else:
            metrics["roc_auc"] = float("nan")
            metrics["pr_auc"] = float("nan")
        metrics["brier"] = _safe_metric(brier_score_loss, y_true, y_prob)
    else:
        metrics["roc_auc"] = float("nan")
        metrics["pr_auc"] = float("nan")
        metrics["brier"] = float("nan")

    return metrics


def calibration_table(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    n_bins: int = 10,
) -> pd.DataFrame:
    """Bin predicted probabilities and report observed positive rate per bin.

    Returns columns: ``bin``, ``bin_low``, ``bin_high``, ``n``,
    ``mean_predicted``, ``observed_rate``, ``gap``.
    """
    if n_bins < 2:
        raise ValueError(f"n_bins must be >= 2, got {n_bins}.")
    y_true = np.asarray(y_true, dtype=int).reshape(-1)
    y_prob = np.asarray(y_prob, dtype=float).reshape(-1)
    if y_true.shape != y_prob.shape:
        raise ValueError("y_true and y_prob must have the same shape.")

    df = pd.DataFrame({"y": y_true, "p": y_prob})
    df["_bin"] = pd.cut(df["p"], bins=n_bins, include_lowest=True)
    grouped = df.groupby("_bin", observed=True).agg(
        n=("y", "size"),
        mean_predicted=("p", "mean"),
        observed_rate=("y", "mean"),
    )
    grouped = grouped.reset_index()
    intervals = grouped["_bin"].astype(object)
    grouped["bin"] = range(len(grouped))
    grouped["bin_low"] = [iv.left if hasattr(iv, "left") else np.nan for iv in intervals]
    grouped["bin_high"] = [iv.right if hasattr(iv, "right") else np.nan for iv in intervals]
    grouped["gap"] = grouped["observed_rate"] - grouped["mean_predicted"]
    return grouped[
        ["bin", "bin_low", "bin_high", "n", "mean_predicted", "observed_rate", "gap"]
    ]


def risk_evaluation_report(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    threshold: float = 0.5,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Return metrics + calibration table in one dict."""
    y_pred = (np.asarray(y_prob, dtype=float) >= threshold).astype(int)
    metrics = classification_metrics(y_true, y_pred, y_prob)
    metrics["threshold"] = float(threshold)
    calib = calibration_table(y_true, y_prob, n_bins=n_bins)
    return {"metrics": metrics, "calibration": calib}