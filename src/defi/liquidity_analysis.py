"""Descriptive DeFi liquidity and collateral analysis.

All statistics are computed from FEATURE-role columns only. The ``repayment_status``
column is FEATURE-role as well, so it may be used for grouping.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..utils.io_utils import read_csv

__all__ = [
    "liquidity_summary",
    "volatility_summary",
    "collateral_distribution",
]

_REQUIRED_COLS = {
    "university_id", "liquidity_score", "volatility_index",
    "collateral_ratio", "lending_activity", "repayment_status",
}


def _load(data: pd.DataFrame | str | Path) -> pd.DataFrame:
    if isinstance(data, pd.DataFrame):
        df = data.copy()
    else:
        df = read_csv(data)
    missing = _REQUIRED_COLS - set(df.columns)
    if missing:
        raise ValueError(f"defi data missing columns: {sorted(missing)}")
    return df


def _describe_by_group(df: pd.DataFrame, group_col: str, value_col: str) -> pd.DataFrame:
    s = df[value_col].astype("Float64").astype(float)
    df = df.assign(_v=s)
    grouped = df.groupby(group_col, dropna=False).agg(
        n=("_v", "size"),
        mean=("_v", "mean"),
        std=("_v", "std"),
        p10=("_v", lambda x: x.quantile(0.10)),
        p25=("_v", lambda x: x.quantile(0.25)),
        median=("_v", "median"),
        p75=("_v", lambda x: x.quantile(0.75)),
        p90=("_v", lambda x: x.quantile(0.90)),
    )
    return grouped.reset_index().sort_values(group_col).reset_index(drop=True)


def liquidity_summary(data: pd.DataFrame | str | Path) -> pd.DataFrame:
    """Liquidity score statistics by repayment status."""
    df = _load(data)
    return _describe_by_group(df, "repayment_status", "liquidity_score")


def volatility_summary(data: pd.DataFrame | str | Path) -> pd.DataFrame:
    """Volatility index statistics by repayment status."""
    df = _load(data)
    return _describe_by_group(df, "repayment_status", "volatility_index")


def collateral_distribution(data: pd.DataFrame | str | Path) -> pd.DataFrame:
    """Collateral ratio distribution by university.

    Returns: university_id, n, mean, std, p10, p50, p90, breach_count
    (rows with collateral_ratio < 1.20), breach_rate.
    """
    df = _load(data)
    df["_coll"] = df["collateral_ratio"].astype("Float64").astype(float)
    df["_breach"] = (df["_coll"] < 1.20).astype(int)
    grouped = df.groupby("university_id", dropna=False).agg(
        n=("_coll", "size"),
        mean=("_coll", "mean"),
        std=("_coll", "std"),
        p10=("_coll", lambda s: s.quantile(0.10)),
        p50=("_coll", lambda s: s.quantile(0.50)),
        p90=("_coll", lambda s: s.quantile(0.90)),
        breach_count=("_breach", "sum"),
    )
    grouped["breach_rate"] = grouped["breach_count"] / grouped["n"].where(
        grouped["n"] > 0, np.nan
    )
    return grouped.reset_index().sort_values("university_id").reset_index(drop=True)