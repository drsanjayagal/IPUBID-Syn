"""Anomaly detection metrics.

Anomaly detection is a ranking problem by default: detectors return a score
and an operator chooses a threshold or an alert budget. The metrics in this
module reflect that:

- ``precision_at_k`` / ``recall_at_k``: how many true anomalies appear in the
  top-k highest-scoring rows.
- ``anomaly_metrics_at_threshold``: standard binary metrics when a threshold
  is applied; includes PR-AUC (a better fit for rare anomalies than ROC-AUC).

All functions treat "higher score" as "more anomalous".
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score

__all__ = [
    "precision_at_k",
    "recall_at_k",
    "anomaly_metrics_at_threshold",
]


def _as_1d(x: np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(x, dtype=float).reshape(-1) if name == "scores" else np.asarray(x, dtype=int).reshape(-1)
    return arr


def precision_at_k(scores: np.ndarray, y_true: np.ndarray, k: int) -> float:
    """Fraction of the top-``k`` highest scores that are true anomalies."""
    s = _as_1d(scores, "scores")
    y = _as_1d(y_true, "labels")
    if s.shape != y.shape:
        raise ValueError("scores and y_true must have the same length.")
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}.")
    if k > len(s):
        raise ValueError(f"k={k} exceeds n={len(s)}.")
    order = np.argsort(-s, kind="stable")[:k]
    return float(y[order].sum() / k)


def recall_at_k(scores: np.ndarray, y_true: np.ndarray, k: int) -> float:
    """Fraction of all true anomalies that appear in the top-``k`` scores."""
    s = _as_1d(scores, "scores")
    y = _as_1d(y_true, "labels")
    if s.shape != y.shape:
        raise ValueError("scores and y_true must have the same length.")
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}.")
    if k > len(s):
        raise ValueError(f"k={k} exceeds n={len(s)}.")
    total_positives = int(y.sum())
    if total_positives == 0:
        return float("nan")
    order = np.argsort(-s, kind="stable")[:k]
    return float(y[order].sum() / total_positives)


def anomaly_metrics_at_threshold(
    scores: np.ndarray,
    y_true: np.ndarray,
    *,
    threshold: float,
) -> dict[str, Any]:
    """Return thresholded binary metrics.

    Returns ``precision``, ``recall``, ``f1``, ``pr_auc``, ``n``,
    ``n_positive``, ``n_flagged``, ``positive_rate``.
    """
    s = _as_1d(scores, "scores")
    y = _as_1d(y_true, "labels")
    if s.shape != y.shape:
        raise ValueError("scores and y_true must have the same length.")

    y_pred = (s > float(threshold)).astype(int)
    n = int(len(y))
    n_pos = int(y.sum())
    n_flagged = int(y_pred.sum())

    if n_pos > 0:
        pr_auc = float(average_precision_score(y, s))
    else:
        pr_auc = float("nan")

    return {
        "n": n,
        "n_positive": n_pos,
        "n_flagged": n_flagged,
        "positive_rate": (n_pos / n) if n else float("nan"),
        "threshold": float(threshold),
        "precision": float(precision_score(y, y_pred, zero_division=0)) if n else float("nan"),
        "recall": float(recall_score(y, y_pred, zero_division=0)) if n else float("nan"),
        "f1": float(f1_score(y, y_pred, zero_division=0)) if n else float("nan"),
        "pr_auc": pr_auc,
    }