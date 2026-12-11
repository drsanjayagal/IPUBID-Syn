"""ROI and budget-efficiency analytics.

The revenue-per-conversion constant matches the generator's value (50,000
INR). If the generator's value changes, both must change together; the
constant is declared here and imported nowhere else to keep the coupling
visible.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from ..data_generation.schema import MARKETING_CHANNELS
from ..utils.io_utils import read_csv

__all__ = [
    "roi_by_channel",
    "budget_efficiency_curve",
    "marginal_return_table",
]

_REVENUE_PER_CONVERSION = 50_000.0


def _load(data: pd.DataFrame | str | Path) -> pd.DataFrame:
    if isinstance(data, pd.DataFrame):
        df = data.copy()
    else:
        df = read_csv(data)
    required = {
        "marketing_channel", "campaign_budget", "conversions", "campaign_roi",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"marketing data missing columns: {sorted(missing)}")
    return df


def roi_by_channel(data: pd.DataFrame | str | Path) -> pd.DataFrame:
    """Per-channel ROI summary with confidence intervals on mean row ROI.

    The mean row ROI is computed on non-null ``campaign_roi`` values. The
    95% CI uses the normal approximation ``mean ± 1.96 * sem``. This is
    descriptive; formal inference is Phase 8.
    """
    df = _load(data)
    rows: list[dict] = []
    for channel in MARKETING_CHANNELS:
        sub = df[df["marketing_channel"] == channel]
        roi_vals = sub["campaign_roi"].astype("Float64").astype(float).dropna()
        n = int(len(roi_vals))
        if n >= 2:
            mean_roi = float(roi_vals.mean())
            sem = float(roi_vals.std(ddof=1) / np.sqrt(n))
            lo, hi = mean_roi - 1.96 * sem, mean_roi + 1.96 * sem
        elif n == 1:
            mean_roi = float(roi_vals.iloc[0])
            lo, hi = np.nan, np.nan
        else:
            mean_roi, lo, hi = np.nan, np.nan, np.nan

        total_budget = float(sub["campaign_budget"].sum())
        total_conversions = int(sub["conversions"].sum())
        total_revenue = total_conversions * _REVENUE_PER_CONVERSION
        total_roi = (
            (total_revenue - total_budget) / total_budget
            if total_budget > 0 else np.nan
        )

        rows.append(
            {
                "channel": channel,
                "n_rows": int(len(sub)),
                "mean_row_roi": mean_roi,
                "mean_row_roi_ci_low": lo,
                "mean_row_roi_ci_high": hi,
                "total_budget": total_budget,
                "total_conversions": total_conversions,
                "total_revenue": total_revenue,
                "aggregate_roi": total_roi,
            }
        )
    return pd.DataFrame(rows)


def budget_efficiency_curve(
    data: pd.DataFrame | str | Path,
    *,
    n_bins: int = 10,
) -> pd.DataFrame:
    """Mean ROI per campaign-budget decile.

    Rows with missing ``campaign_roi`` or non-positive budget are dropped.
    Bins are deciles of ``campaign_budget`` computed with ``pd.qcut``; ties
    are handled with ``duplicates='drop'``.
    """
    if n_bins < 2:
        raise ValueError(f"n_bins must be >= 2, got {n_bins}.")
    df = _load(data)
    df = df.dropna(subset=["campaign_budget", "campaign_roi"]).copy()
    df = df[df["campaign_budget"] > 0]
    if df.empty:
        return pd.DataFrame(
            columns=["bin", "budget_low", "budget_high", "n_rows", "mean_roi"]
        )
    df["_budget_bin"] = pd.qcut(
        df["campaign_budget"], q=n_bins, duplicates="drop"
    )
    grouped = df.groupby("_budget_bin", observed=True).agg(
        n_rows=("campaign_roi", "size"),
        mean_roi=("campaign_roi", "mean"),
        budget_low=("campaign_budget", "min"),
        budget_high=("campaign_budget", "max"),
    )
    grouped = grouped.reset_index()
    grouped["bin"] = range(len(grouped))
    return grouped[["bin", "budget_low", "budget_high", "n_rows", "mean_roi"]]


def marginal_return_table(
    data: pd.DataFrame | str | Path,
    *,
    n_points: int = 25,
) -> pd.DataFrame:
    """Isotonic fit of mean ROI vs. budget, evaluated at ``n_points`` budgets.

    Returns a monotonically non-increasing estimate of mean ROI as a
    function of campaign budget, which is the standard shape of a
    diminishing-return curve. Isotonic regression imposes monotonicity
    because the empirical relationship can be noisy at the tails.
    """
    if n_points < 2:
        raise ValueError(f"n_points must be >= 2, got {n_points}.")
    df = _load(data)
    df = df.dropna(subset=["campaign_budget", "campaign_roi"]).copy()
    df = df[df["campaign_budget"] > 0]
    if len(df) < 5:
        return pd.DataFrame(columns=["budget", "estimated_mean_roi", "n_obs"])

    X = df["campaign_budget"].astype(float).to_numpy()
    y = df["campaign_roi"].astype(float).to_numpy()

    model = IsotonicRegression(increasing=False, out_of_bounds="clip")
    model.fit(X, y)

    grid = np.linspace(float(X.min()), float(X.max()), n_points)
    estimated = model.predict(grid)

    # Per-point count of observations near the grid point (for transparency).
    n_obs = []
    window = (grid[1] - grid[0]) / 2.0
    for g in grid:
        n_obs.append(int(np.sum((X >= g - window) & (X <= g + window))))

    return pd.DataFrame(
        {
            "budget": grid,
            "estimated_mean_roi": estimated,
            "n_obs": n_obs,
        }
    )