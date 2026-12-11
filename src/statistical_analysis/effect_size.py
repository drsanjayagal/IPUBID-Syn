"""Standardized effect sizes for paired comparisons.

All three effect-size measures take two 1-D arrays and return a scalar plus
a magnitude descriptor. Conventions:

- Cohen's d: 0.2 small, 0.5 medium, 0.8 large (Cohen 1988).
- Cliff's delta: |d| 0.147 small, 0.33 medium, 0.474 large (Romano et al. 2006).
- Rank-biserial r: same as Cliff's delta; magnitude descriptors identical.

NaN values are dropped pairwise before computation. The returned dict always
has ``value``, ``magnitude``, and ``n_pairs``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import stats

__all__ = ["cohens_d", "cliffs_delta", "rank_biserial"]


def _magnitude(d: float, thresholds: tuple[float, float, float]) -> str:
    ad = abs(d)
    if not np.isfinite(ad):
        return "undefined"
    if ad < thresholds[0]:
        return "negligible"
    if ad < thresholds[1]:
        return "small"
    if ad < thresholds[2]:
        return "medium"
    return "large"


def cohens_d(
    a: np.ndarray,
    b: np.ndarray,
    *,
    paired: bool = False,
    pooled: bool = True,
) -> dict[str, Any]:
    """Cohen's d for the difference ``mean(a) - mean(b)``.

    - ``paired=False`` uses the pooled standard deviation (Cohen's classical form).
    - ``paired=True`` uses the standard deviation of the paired differences
      (Cohen's d_z, the appropriate form for within-subject designs such as
      per-fold comparisons).
    """
    a_arr = np.asarray(a, dtype=float).reshape(-1)
    b_arr = np.asarray(b, dtype=float).reshape(-1)
    if a_arr.shape != b_arr.shape:
        raise ValueError("a and b must have the same length.")
    mask = np.isfinite(a_arr) & np.isfinite(b_arr)
    a_v, b_v = a_arr[mask], b_arr[mask]
    n = int(a_v.size)
    if n < 2:
        return {"value": float("nan"), "magnitude": "undefined", "n_pairs": n}

    diff_mean = float(a_v.mean() - b_v.mean())
    if paired:
        diff = a_v - b_v
        sd = float(diff.std(ddof=1))
    else:
        sd_a = float(a_v.std(ddof=1))
        sd_b = float(b_v.std(ddof=1))
        if pooled:
            # Pooled SD with equal-weight form.
            sd = float(np.sqrt((sd_a ** 2 + sd_b ** 2) / 2.0))
        else:
            sd = sd_a

    if sd == 0.0:
        return {"value": float("nan"), "magnitude": "undefined", "n_pairs": n}

    d = diff_mean / sd
    return {
        "value": float(d),
        "magnitude": _magnitude(d, (0.2, 0.5, 0.8)),
        "n_pairs": n,
    }


def cliffs_delta(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    """Cliff's delta: ``P(a > b) - P(a < b)``.

    Range [-1, 1]. Distribution-free, robust to non-normality. Computed in
    O(n_a * n_b) by outer comparison; callers should subsample if n is large.
    """
    a_arr = np.asarray(a, dtype=float).reshape(-1)
    b_arr = np.asarray(b, dtype=float).reshape(-1)
    a_v = a_arr[np.isfinite(a_arr)]
    b_v = b_arr[np.isfinite(b_arr)]
    n_a, n_b = int(a_v.size), int(b_v.size)
    if n_a == 0 or n_b == 0:
        return {"value": float("nan"), "magnitude": "undefined", "n_pairs": 0}

    # Outer comparison: positive - negative, ignore equal (contributes 0).
    gt = (a_v[:, None] > b_v[None, :]).sum()
    lt = (a_v[:, None] < b_v[None, :]).sum()
    delta = float((gt - lt) / (n_a * n_b))
    return {
        "value": delta,
        "magnitude": _magnitude(delta, (0.147, 0.33, 0.474)),
        "n_pairs": n_a + n_b,
    }


def rank_biserial(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    """Rank-biserial correlation from the Wilcoxon signed-rank test.

    Computed as ``1 - 2 * (W_minus / (W_plus + W_minus))`` where ``W_plus``
    is the sum of positive ranks and ``W_minus`` is the sum of negative
    ranks of the paired differences. Range [-1, 1]; magnitude descriptors
    match Cliff's delta. This is the correct effect size for the Wilcoxon
    signed-rank test that :func:`wilcoxon_paired` runs.
    """
    a_arr = np.asarray(a, dtype=float).reshape(-1)
    b_arr = np.asarray(b, dtype=float).reshape(-1)
    if a_arr.shape != b_arr.shape:
        raise ValueError("a and b must have the same length.")
    mask = np.isfinite(a_arr) & np.isfinite(b_arr)
    a_v, b_v = a_arr[mask], b_arr[mask]
    diff = a_v - b_v
    nonzero = diff != 0
    diff = diff[nonzero]
    n = int(diff.size)
    if n < 2:
        return {"value": float("nan"), "magnitude": "undefined", "n_pairs": n}

    ranks = stats.rankdata(np.abs(diff))
    w_plus = float(ranks[diff > 0].sum())
    w_minus = float(ranks[diff < 0].sum())
    total = w_plus + w_minus
    if total == 0:
        return {"value": float("nan"), "magnitude": "undefined", "n_pairs": n}
    r = float(1.0 - 2.0 * (w_minus / total))
    return {
        "value": r,
        "magnitude": _magnitude(r, (0.147, 0.33, 0.474)),
        "n_pairs": n,
    }