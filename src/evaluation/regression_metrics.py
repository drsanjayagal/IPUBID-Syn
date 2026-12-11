"""Regression metrics.

All metrics that require non-zero targets (MAPE, R² numerator) return
``float("nan")`` under degenerate inputs and record the reason in the
``degenerate_reason`` field.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    root_mean_squared_error,
)

__all__ = ["regression_metrics"]


def _safe(fn, *args, **kwargs) -> float:
    try:
        v = fn(*args, **kwargs)
        return float(v) if np.isscalar(v) or hasattr(v, "__float__") else float("nan")
    except (ValueError, ZeroDivisionError):
        return float("nan")


def regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, Any]:
    """Return a dict of regression metrics.

    Parameters
    ----------
    y_true, y_pred:
        1-D arrays. Rows with any NaN in either array are dropped; the count
        dropped is reported as ``n_dropped``.

    Returns
    -------
    Dict with ``n``, ``n_dropped``, ``rmse``, ``mae``, ``r2``, ``mape``,
    ``spearman_rho``, ``spearman_pvalue``, ``pearson_r``, ``pearson_pvalue``,
    ``mean_residual``, ``degenerate_reason``.
    """
    y_t = np.asarray(y_true, dtype=float).reshape(-1)
    y_p = np.asarray(y_pred, dtype=float).reshape(-1)
    if y_t.shape != y_p.shape:
        raise ValueError(f"y_true and y_pred shapes differ: {y_t.shape} vs {y_p.shape}.")

    mask = np.isfinite(y_t) & np.isfinite(y_p)
    n_dropped = int((~mask).sum())
    y_t = y_t[mask]
    y_p = y_p[mask]
    n = int(y_t.size)

    reason_parts: list[str] = []
    if n == 0:
        reason_parts.append("no rows after NaN drop")
    if n > 0 and float(y_t.std()) == 0.0:
        reason_parts.append("constant y_true")

    if n == 0:
        return {
            "n": 0, "n_dropped": n_dropped,
            "rmse": float("nan"), "mae": float("nan"), "r2": float("nan"),
            "mape": float("nan"),
            "spearman_rho": float("nan"), "spearman_pvalue": float("nan"),
            "pearson_r": float("nan"), "pearson_pvalue": float("nan"),
            "mean_residual": float("nan"),
            "degenerate_reason": "; ".join(reason_parts),
        }

    rmse = _safe(root_mean_squared_error, y_t, y_p)
    mae = _safe(mean_absolute_error, y_t, y_p)
    r2 = _safe(r2_score, y_t, y_p)

    # MAPE: guarded, only over non-zero |y_true|.
    nonzero = np.abs(y_t) > 1e-12
    if nonzero.any():
        mape = float(np.mean(np.abs((y_t[nonzero] - y_p[nonzero]) / y_t[nonzero])))
    else:
        mape = float("nan")
        reason_parts.append("MAPE undefined (all y_true == 0)")

    if n >= 3 and float(y_t.std()) > 0 and float(y_p.std()) > 0:
        rho, rho_p = spearmanr(y_t, y_p)
        r, r_p = pearsonr(y_t, y_p)
        spearman_rho, spearman_p = float(rho), float(rho_p)
        pearson_r, pearson_p = float(r), float(r_p)
    else:
        spearman_rho = spearman_p = pearson_r = pearson_p = float("nan")
        if n < 3:
            reason_parts.append("correlations require n >= 3")

    return {
        "n": n, "n_dropped": n_dropped,
        "rmse": rmse, "mae": mae, "r2": r2, "mape": mape,
        "spearman_rho": spearman_rho, "spearman_pvalue": spearman_p,
        "pearson_r": pearson_r, "pearson_pvalue": pearson_p,
        "mean_residual": float(np.mean(y_p - y_t)),
        "degenerate_reason": "; ".join(reason_parts),
    }