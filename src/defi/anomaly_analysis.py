"""DeFi anomaly analysis with an injected detector.

The detector is not imported from ``src.models``; it is passed in by the
caller (typically ``experiment_05_defi.py``). This keeps the dependency
graph acyclic: analytics depends on data + schema, models depends on
nothing above it, and the experiment layer wires them together.
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np
import pandas as pd

from .risk_engine import engineered_features

__all__ = [
    "AnomalyDetectorProtocol",
    "anomaly_scores_and_labels",
    "score_distribution",
]


@runtime_checkable
class AnomalyDetectorProtocol(Protocol):
    """Minimal interface expected from any anomaly detector."""

    def fit(self, X: np.ndarray) -> "AnomalyDetectorProtocol":
        ...

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """Return anomaly scores; higher means more anomalous."""
        ...


def anomaly_scores_and_labels(
    data: pd.DataFrame | str | Path,
    detector: AnomalyDetectorProtocol,
) -> pd.DataFrame:
    """Fit ``detector`` on engineered features and return scores.

    Returns a DataFrame with columns:

    - ``row_index``: original row index from the source DataFrame
    - ``score``: raw decision_function output (higher = more anomalous)
    - ``predicted_anomaly``: bool, ``score > threshold`` where
      ``threshold`` is the score at the (1 - contamination) quantile.

    The threshold is derived from the scores themselves (not from any
    label), so this is an unsupervised detection procedure.
    """
    if not hasattr(detector, "fit") or not hasattr(detector, "decision_function"):
        raise TypeError(
            "detector must implement fit() and decision_function()."
        )

    df = data.copy() if isinstance(data, pd.DataFrame) else None
    X = engineered_features(data)
    X_arr = X.to_numpy(dtype=float)

    fitted = detector.fit(X_arr)
    scores = fitted.decision_function(X_arr)
    scores = np.asarray(scores, dtype=float).reshape(-1)

    if scores.size != len(X):
        raise RuntimeError(
            f"Detector returned {scores.size} scores for {len(X)} rows."
        )

    contamination = getattr(detector, "contamination", 0.05)
    try:
        contamination = float(contamination)
    except (TypeError, ValueError):
        contamination = 0.05
    contamination = max(min(contamination, 0.99), 0.001)

    threshold = float(np.quantile(scores, 1.0 - contamination))
    predicted = scores > threshold

    out = pd.DataFrame(
        {
            "row_index": X.index.to_numpy(),
            "score": scores,
            "predicted_anomaly": predicted,
        }
    )

    # If original df was a DataFrame, attach any label columns if present.
    if df is not None:
        for label_col in ("financial_risk_label", "transaction_anomaly"):
            if label_col in df.columns:
                out[label_col] = df[label_col].astype("Float64").astype(float).to_numpy()

    return out


def score_distribution(
    results: pd.DataFrame,
    *,
    label_col: str = "transaction_anomaly",
    n_bins: int = 20,
) -> pd.DataFrame:
    """Score distribution per true label, if a label column is available.

    Parameters
    ----------
    results:
        Output of :func:`anomaly_scores_and_labels`. Must include ``score``
        and, if used, ``label_col``.
    label_col:
        Either ``"transaction_anomaly"`` or ``"financial_risk_label"``.

    Returns
    -------
    DataFrame with columns ``bin``, ``bin_low``, ``bin_high``,
    ``label_0_count``, ``label_1_count``. ``label_1`` is the positive class.
    Empty DataFrame if ``label_col`` is absent.
    """
    if "score" not in results.columns:
        raise ValueError("results must have a 'score' column.")
    if label_col not in results.columns:
        return pd.DataFrame(
            columns=["bin", "bin_low", "bin_high", "label_0_count", "label_1_count"]
        )
    if n_bins < 2:
        raise ValueError(f"n_bins must be >= 2, got {n_bins}.")

    df = results[["score", label_col]].copy()
    df = df.rename(columns={label_col: "_label"})
    df = df.dropna(subset=["score", "_label"])

    if df.empty:
        return pd.DataFrame(
            columns=["bin", "bin_low", "bin_high", "label_0_count", "label_1_count"]
        )

    df["_bin"] = pd.cut(df["score"], bins=n_bins, include_lowest=True)
    grouped = df.groupby("_bin", observed=True).apply(
        lambda g: pd.Series(
            {
                "label_0_count": int((g["_label"] == 0).sum()),
                "label_1_count": int((g["_label"] == 1).sum()),
            }
        )
    ).reset_index()

    intervals = grouped["_bin"].astype(object)
    grouped["bin"] = range(len(grouped))
    grouped["bin_low"] = [iv.left if hasattr(iv, "left") else np.nan for iv in intervals]
    grouped["bin_high"] = [iv.right if hasattr(iv, "right") else np.nan for iv in intervals]
    return grouped[["bin", "bin_low", "bin_high", "label_0_count", "label_1_count"]]