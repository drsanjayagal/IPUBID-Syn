"""Campaign-level aggregations: channel and campaign-type summaries.

All rates are computed with explicit denominators so that zero-impression
rows cannot produce NaN or inf. Revenue uses the same per-conversion value
(50,000 INR) as the generator, so ROI computed here equals ROI in the CSV
up to rounding.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..data_generation.schema import CAMPAIGN_TYPES, MARKETING_CHANNELS
from ..utils.io_utils import read_csv

__all__ = ["channel_summary", "campaign_type_summary", "full_analytics"]

_REVENUE_PER_CONVERSION = 50_000.0


def _load(data: pd.DataFrame | str | Path) -> pd.DataFrame:
    if isinstance(data, pd.DataFrame):
        df = data.copy()
    else:
        df = read_csv(data, parse_dates=["campaign_date"])
    required = {
        "campaign_id", "university_id", "campaign_type", "marketing_channel",
        "campaign_date", "campaign_budget", "impressions", "clicks", "leads",
        "applications", "conversions", "conversion_rate", "campaign_roi",
        "converted",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"marketing data missing columns: {sorted(missing)}")
    if "campaign_date" in df.columns and not pd.api.types.is_datetime64_any_dtype(
        df["campaign_date"]
    ):
        df["campaign_date"] = pd.to_datetime(df["campaign_date"])
    return df


def _safe_div(num: pd.Series, den: pd.Series) -> pd.Series:
    return num / den.where(den > 0, np.nan)


def _aggregate(df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    """Generic per-group aggregation with rate and cost metrics."""
    grouped = df.groupby(group_col, dropna=False).agg(
        n_rows=(group_col, "size"),
        total_budget=("campaign_budget", "sum"),
        total_impressions=("impressions", "sum"),
        total_clicks=("clicks", "sum"),
        total_leads=("leads", "sum"),
        total_applications=("applications", "sum"),
        total_conversions=("conversions", "sum"),
        n_converted=(("converted"), lambda s: int(pd.Series(s).astype("Float64").astype(float).fillna(0).sum())),
    )
    grouped["ctr"] = _safe_div(grouped["total_clicks"], grouped["total_impressions"])
    grouped["lead_rate"] = _safe_div(grouped["total_leads"], grouped["total_clicks"])
    grouped["application_rate"] = _safe_div(
        grouped["total_applications"], grouped["total_leads"]
    )
    grouped["conversion_rate"] = _safe_div(
        grouped["total_conversions"], grouped["total_applications"]
    )
    grouped["cpl"] = _safe_div(grouped["total_budget"], grouped["total_leads"])
    grouped["cpa"] = _safe_div(
        grouped["total_budget"], grouped["total_applications"]
    )
    grouped["cost_per_conversion"] = _safe_div(
        grouped["total_budget"], grouped["total_conversions"]
    )
    grouped["attributed_revenue"] = grouped["total_conversions"] * _REVENUE_PER_CONVERSION
    grouped["roi"] = _safe_div(
        grouped["attributed_revenue"] - grouped["total_budget"],
        grouped["total_budget"],
    )
    return grouped.reset_index()


def _ensure_vocabulary(df: pd.DataFrame, group_col: str, vocabulary: tuple[str, ...]) -> pd.DataFrame:
    """Guarantee one row per declared vocabulary value, filled with zeros."""
    present = set(df[group_col].astype(str).tolist())
    missing = [v for v in vocabulary if v not in present]
    if not missing:
        return df.sort_values(group_col).reset_index(drop=True)

    template = df.iloc[0].to_dict()
    extra_rows = []
    for value in missing:
        row = {k: (0 if pd.api.types.is_numeric_dtype(type(v)) else v) for k, v in template.items()}
        row[group_col] = value
        # Numeric rate fields become NaN, since there are no observations.
        for col in ("ctr", "lead_rate", "application_rate", "conversion_rate",
                    "cpl", "cpa", "cost_per_conversion", "roi"):
            row[col] = np.nan
        extra_rows.append(row)

    combined = pd.concat(
        [df, pd.DataFrame(extra_rows)], ignore_index=True
    )
    return combined.sort_values(group_col).reset_index(drop=True)


def channel_summary(data: pd.DataFrame | str | Path) -> pd.DataFrame:
    """Aggregate by ``marketing_channel``.

    Returns one row per channel in :data:`MARKETING_CHANNELS`, with totals,
    rates, cost metrics, and ROI.
    """
    df = _load(data)
    agg = _aggregate(df, "marketing_channel")
    agg = _ensure_vocabulary(agg, "marketing_channel", MARKETING_CHANNELS)
    agg = agg.rename(columns={"marketing_channel": "channel"})
    return agg.sort_values("channel").reset_index(drop=True)


def campaign_type_summary(data: pd.DataFrame | str | Path) -> pd.DataFrame:
    """Aggregate by ``campaign_type``.

    Returns one row per type in :data:`CAMPAIGN_TYPES`.
    """
    df = _load(data)
    agg = _aggregate(df, "campaign_type")
    agg = _ensure_vocabulary(agg, "campaign_type", CAMPAIGN_TYPES)
    return agg.sort_values("campaign_type").reset_index(drop=True)


def full_analytics(data: pd.DataFrame | str | Path) -> dict[str, pd.DataFrame]:
    """Return the standard marketing analytics bundle."""
    df = _load(data)
    return {
        "channel_summary": channel_summary(df),
        "campaign_type_summary": campaign_type_summary(df),
        "overall": _overall(df),
    }


def _overall(df: pd.DataFrame) -> pd.DataFrame:
    """One-row DataFrame with overall totals and rates."""
    total_budget = float(df["campaign_budget"].sum())
    total_impressions = int(df["impressions"].sum())
    total_clicks = int(df["clicks"].sum())
    total_leads = int(df["leads"].sum())
    total_applications = int(df["applications"].sum())
    total_conversions = int(df["conversions"].sum())
    converted_rate = float(
        df["converted"].astype("Float64").astype(float).fillna(0.0).mean()
    )
    row = {
        "n_rows": int(len(df)),
        "n_campaigns": int(df["campaign_id"].nunique()),
        "n_universities": int(df["university_id"].nunique()),
        "total_budget": total_budget,
        "total_impressions": total_impressions,
        "total_clicks": total_clicks,
        "total_leads": total_leads,
        "total_applications": total_applications,
        "total_conversions": total_conversions,
        "overall_ctr": (total_clicks / total_impressions) if total_impressions else np.nan,
        "overall_converted_rate": converted_rate,
        "attributed_revenue": total_conversions * _REVENUE_PER_CONVERSION,
        "overall_roi": (
            (total_conversions * _REVENUE_PER_CONVERSION - total_budget) / total_budget
            if total_budget > 0 else np.nan
        ),
    }
    return pd.DataFrame([row])