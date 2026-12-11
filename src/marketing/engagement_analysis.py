"""Student-engagement analytics: correlations and segment summaries.

No post-outcome columns (``loyalty_score``, ``token_participation``,
``retention_status``) are used here. This is deliberate: engagement analysis
characterises observable inputs and must not bleed results into the E1 fit.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from ..utils.io_utils import read_csv

__all__ = [
    "engagement_correlation",
    "engagement_by_program",
    "engagement_by_study_year",
]


def _load_students(data: pd.DataFrame | str | Path) -> pd.DataFrame:
    if isinstance(data, pd.DataFrame):
        df = data.copy()
    else:
        df = read_csv(data)
    required = {
        "engagement_score", "website_visits", "campaign_interactions",
        "application_completion", "scholarship_interest",
        "academic_program", "study_year",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"students data missing columns: {sorted(missing)}")
    return df


def engagement_correlation(data: pd.DataFrame | str | Path) -> pd.DataFrame:
    """Spearman correlation of engagement with each digital-behaviour column.

    Returns one row per behaviour column, with ``rho`` and ``pvalue``.
    Missing values in either column are dropped pairwise.
    """
    df = _load_students(data)
    engagement = df["engagement_score"].astype("Float64").astype(float)

    behaviours = [
        ("website_visits", "Int64"),
        ("campaign_interactions", "Int64"),
        ("application_completion", "boolean"),
        ("scholarship_interest", "boolean"),
    ]
    rows = []
    for col, _ in behaviours:
        x = df[col]
        # Coerce booleans to float; leave numeric columns as-is.
        x = x.astype("Float64").astype(float)
        mask = engagement.notna() & x.notna()
        if int(mask.sum()) < 3:
            rho, pval = np.nan, np.nan
        else:
            rho, pval = spearmanr(engagement[mask], x[mask])
        rows.append({"behaviour": col, "rho": float(rho), "pvalue": float(pval), "n": int(mask.sum())})

    return pd.DataFrame(rows)


def engagement_by_program(data: pd.DataFrame | str | Path) -> pd.DataFrame:
    """Per-program engagement mean, median, and quartiles."""
    df = _load_students(data)
    eng = df["engagement_score"].astype("Float64").astype(float)
    df = df.assign(_eng=eng)
    grouped = df.groupby("academic_program", dropna=False).agg(
        n_rows=("academic_program", "size"),
        engagement_mean=("_eng", "mean"),
        engagement_median=("_eng", "median"),
        engagement_p25=("_eng", lambda s: s.quantile(0.25)),
        engagement_p75=("_eng", lambda s: s.quantile(0.75)),
    )
    return grouped.reset_index().sort_values("academic_program").reset_index(drop=True)


def engagement_by_study_year(data: pd.DataFrame | str | Path) -> pd.DataFrame:
    """Per-study-year engagement summary."""
    df = _load_students(data)
    eng = df["engagement_score"].astype("Float64").astype(float)
    df = df.assign(_eng=eng)
    grouped = df.groupby("study_year", dropna=False).agg(
        n_rows=("study_year", "size"),
        engagement_mean=("_eng", "mean"),
        engagement_median=("_eng", "median"),
        engagement_std=("_eng", "std"),
    )
    return grouped.reset_index().sort_values("study_year").reset_index(drop=True)