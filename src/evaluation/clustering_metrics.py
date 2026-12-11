"""Clustering metrics and cross-seed stability.

The three standard internal metrics (silhouette, Davies-Bouldin,
Calinski-Harabasz) score a single partition. ``stability_score`` measures
how consistent a partition is across seeds by fitting the same estimator on
the same data with different ``random_state`` values and comparing the
resulting label assignments via the Adjusted Rand Index.

Stability requires the estimator to accept a ``random_state`` parameter;
estimators that do not (DBSCAN, Agglomerative without a random init) are
skipped with a recorded reason.
"""

from __future__ import annotations

import inspect
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)

__all__ = ["clustering_metrics", "stability_score"]


def clustering_metrics(
    X: np.ndarray,
    labels: np.ndarray,
    *,
    sample_size: int | None = None,
    random_state: int | None = None,
) -> dict[str, Any]:
    """Return internal clustering metrics for a single partition.

    Parameters
    ----------
    X:
        ``(n_samples, n_features)`` numeric matrix.
    labels:
        Cluster labels. ``-1`` is treated as noise (DBSCAN) and excluded
        from metric computation.
    sample_size:
        If supplied and less than ``n``, silhouette is computed on a random
        subsample. Davies-Bouldin and Calinski-Harabasz use the full data.
    random_state:
        Seed for the silhouette subsample.

    Returns
    -------
    Dict with ``n_samples``, ``n_clusters``, ``n_noise``, ``silhouette``,
    ``davies_bouldin``, ``calinski_harabasz``, and ``degenerate_reason``.
    """
    X_arr = np.asarray(X, dtype=float)
    labels_arr = np.asarray(labels).reshape(-1)
    if X_arr.ndim != 2:
        raise ValueError(f"X must be 2-D, got shape {X_arr.shape}.")
    if X_arr.shape[0] != labels_arr.shape[0]:
        raise ValueError("X rows and labels length must match.")

    n = int(labels_arr.shape[0])
    noise_mask = labels_arr == -1
    n_noise = int(noise_mask.sum())
    X_clean = X_arr[~noise_mask]
    labels_clean = labels_arr[~noise_mask]
    n_clusters = int(len(set(labels_clean.tolist()))) if len(labels_clean) > 0 else 0

    reason_parts: list[str] = []
    result: dict[str, Any] = {
        "n_samples": n,
        "n_clusters": n_clusters,
        "n_noise": n_noise,
        "silhouette": float("nan"),
        "davies_bouldin": float("nan"),
        "calinski_harabasz": float("nan"),
        "degenerate_reason": "",
    }

    if n_clusters < 2 or len(X_clean) < 3:
        reason_parts.append("fewer than 2 clusters or < 3 non-noise samples")
        result["degenerate_reason"] = "; ".join(reason_parts)
        return result

    # Silhouette (optionally subsampled).
    try:
        if sample_size is not None and sample_size < len(X_clean):
            result["silhouette"] = float(
                silhouette_score(
                    X_clean, labels_clean,
                    sample_size=int(sample_size),
                    random_state=random_state,
                )
            )
        else:
            result["silhouette"] = float(silhouette_score(X_clean, labels_clean))
    except ValueError as exc:
        reason_parts.append(f"silhouette: {exc}")

    try:
        result["davies_bouldin"] = float(davies_bouldin_score(X_clean, labels_clean))
    except ValueError as exc:
        reason_parts.append(f"davies_bouldin: {exc}")

    try:
        result["calinski_harabasz"] = float(calinski_harabasz_score(X_clean, labels_clean))
    except ValueError as exc:
        reason_parts.append(f"calinski_harabasz: {exc}")

    result["degenerate_reason"] = "; ".join(reason_parts)
    return result


def stability_score(
    estimator: Any,
    X: np.ndarray,
    *,
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4),
    **fit_kwargs: Any,
) -> dict[str, Any]:
    """Measure partition stability across seeds via Adjusted Rand Index.

    For each pair of seeds, fits a fresh clone of ``estimator`` with
    ``random_state=seed`` and computes the ARI between the two label
    vectors. Returns the mean ARI across all seed pairs.

    If ``estimator`` does not accept ``random_state``, returns
    ``{"mean_ari": NaN, "reason": "estimator has no random_state parameter",
    "n_pairs": 0}``.

    Parameters
    ----------
    estimator:
        Unfitted clustering estimator (must have ``fit_predict``).
    X:
        Numeric matrix.
    seeds:
        Random seeds to try. Must have at least 2 entries.
    fit_kwargs:
        Extra args passed to ``fit_predict``.
    """
    if len(seeds) < 2:
        raise ValueError(f"seeds must have >= 2 entries, got {len(seeds)}.")
    try:
        params = inspect.signature(estimator.__class__.__init__).parameters
    except (ValueError, TypeError):
        params = {}
    if "random_state" not in params:
        return {
            "mean_ari": float("nan"),
            "min_ari": float("nan"),
            "n_pairs": 0,
            "reason": "estimator has no random_state parameter",
        }

    labelings: list[np.ndarray] = []
    for s in seeds:
        est = clone(estimator)
        est.set_params(random_state=int(s))
        labels = est.fit_predict(X, **fit_kwargs)
        labelings.append(np.asarray(labels).reshape(-1))

    aris: list[float] = []
    for i in range(len(labelings)):
        for j in range(i + 1, len(labelings)):
            aris.append(float(adjusted_rand_score(labelings[i], labelings[j])))

    return {
        "mean_ari": float(np.mean(aris)),
        "min_ari": float(np.min(aris)),
        "n_pairs": len(aris),
        "reason": "",
    }