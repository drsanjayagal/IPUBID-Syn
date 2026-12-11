"""Conversion-focused analytics with an explicit chi-square test.

The chi-square test on (channel, converted) is descriptive. It is reported
in E2's table but is not used to select features. Feature selection for E2
happens in :mod:`src.feature_engineering.feature_builder` and is based on
schema-declared feature groups, not on this test.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

from ..data_generation.schema import CAMPAIGN_TYPES, MARKETING_CHANNELS
from ..utils.io_utils import read_csv

__all__ = [
    "conversion_by_channel",
    "conversion_by_campaign_type",
    "funnel_by_channel",
    "converted_rate_summary",
]


def _load(data: pd.DataFrame | str | Path) -> pd.DataFrame:
    if isinstance(data, pd.DataFrame):
        df = data.copy()
    else:
        df = read_csv(data)
    required = {
        "university_id", "campaign_type", "marketing_channel",
        "campaign_budget", "impressions", "clicks", "leads", "applications",
        "conversions", "converted",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"marketing data missing columns: {sorted(missing)}")
    return df


def _conv_bool(series: pd.Series) -> pd.Series:
    return series.astype("Float64").astype(float).fillna(0.0)


def conversion_by_channel(data: pd.DataFrame | str | Path) -> pd.DataFrame:
    """Per-channel conversion metrics plus a chi-square test statistic.

    Columns: channel, n_rows, n_converted, converted_rate, chi2_stat,
    chi2_pvalue. The chi-square is computed once on the full (channel,
    converted) contingency table and the same p-value is reported on every
    row of the returned DataFrame, because the test is global.
    """
    df = _load(data)
    df["_conv"] = _conv_bool(df["converted"])

    table = pd.crosstab(df["marketing_channel"], df["_conv"])
    # Ensure both columns exist even if no positive/negative present.
    for col in (0.0, 1.0):
        if col not in table.columns:
            table[col] = 0
    table = table[[0.0, 1.0]]

    chi2, pval = np.nan, np.nan
    if table.values.sum() > 0 and (table.sum(axis=0) > 0).all() and (table.sum(axis=1) > 0).all():
        try:
            chi2, pval, _, _ = chi2_contingency(table.values)
        except ValueError:
            pass

    grouped = df.groupby("marketing_channel", dropna=False).agg(
        n_rows=("marketing_channel", "size"),
        n_converted=("_conv", "sum"),
    )
    grouped["converted_rate"] = grouped["n_converted"] / grouped["n_rows"].where(
        grouped["n_rows"] > 0, np.nan
    )
    grouped["chi2_stat"] = chi2
    grouped["chi2_pvalue"] = pval

    # Exhaustive over declared vocabulary.
    present = set(grouped.index.astype(str))
    for value in MARKETING_CHANNELS:
        if value not in present:
            grouped.loc[value, ["n_rows", "n_converted"]] = 0
            grouped.loc[value, "converted_rate"] = np.nan

    result = grouped.reset_index().rename(columns={"marketing_channel": "channel"})
    return result.sort_values("channel").reset_index(drop=True)


def conversion_by_campaign_type(data: pd.DataFrame | str | Path) -> pd.DataFrame:
    """Per-campaign-type conversion metrics."""
    df = _load(data)
    df["_conv"] = _conv_bool(df["converted"])
    grouped = df.groupby("campaign_type", dropna=False).agg(
        n_rows=("campaign_type", "size"),
        n_converted=("_conv", "sum"),
        mean_conversions=("conversions", "mean"),
        total_conversions=("conversions", "sum"),
    )
    grouped["converted_rate"] = grouped["n_converted"] / grouped["n_rows"].where(
        grouped["n_rows"] > 0, np.nan
    )
    present = set(grouped.index.astype(str))
    for value in CAMPAIGN_TYPES:
        if value not in present:
            grouped.loc[value, ["n_rows", "n_converted"]] = 0
            grouped.loc[value, "converted_rate"] = np.nan
    return (
        grouped.reset_index()
        .sort_values("campaign_type")
        .reset_index(drop=True)
    )


def funnel_by_channel(data: pd.DataFrame | str | Path) -> pd.DataFrame:
    """Per-channel funnel rates: impressions -> clicks -> leads -> apps -> conv.

    All rates are relative to the *previous* stage, not the first stage.
    Adds an end-to-end rate from impressions to conversions.
    """
    df = _load(data)
    agg = df.groupby("marketing_channel", dropna=False).agg(
        n_rows=("marketing_channel", "size"),
        impressions=("impressions", "sum"),
        clicks=("clicks", "sum"),
        leads=("leads", "sum"),
        applications=("applications", "sum"),
        conversions=("conversions", "sum"),
    )

    def _safe(num: pd.Series, den: pd.Series) -> pd.Series:
        return num / den.where(den > 0, np.nan)

    agg["impression_to_click"] = _safe(agg["clicks"], agg["impressions"])
    agg["click_to_lead"] = _safe(agg["leads"], agg["clicks"])
    agg["lead_to_application"] = _safe(agg["applications"], agg["leads"])
    agg["application_to_conversion"] = _safe(agg["conversions"], agg["applications"])
    agg["end_to_end"] = _safe(agg["conversions"], agg["impressions"])

    present = set(agg.index.astype(str))
    for value in MARKETING_CHANNELS:
        if value not in present:
            agg.loc[value, :] = 0.0
            for col in ("impression_to_click", "click_to_lead",
                        "lead_to_application", "application_to_conversion",
                        "end_to_end"):
                agg.loc[value, col] = np.nan

    return (
        agg.reset_index().rename(columns={"marketing_channel": "channel"})
        .sort_values("channel")
        .reset_index(drop=True)
    )


def converted_rate_summary(data: pd.DataFrame | str | Path) -> pd.DataFrame:
    """Per-university converted rate.

    This is the granularity used for the "conversion prediction" framing of
    E2: each row corresponds to a university and shows how often its
    campaign-channel-day records reach the ``converted`` threshold.
    """
    df = _load(data)
    df["_conv"] = _conv_bool(df["converted"])
    grouped = df.groupby("university_id", dropna=False).agg(
        n_rows=("university_id", "size"),
        n_converted=("_conv", "sum"),
    )
    grouped["converted_rate"] = grouped["n_converted"] / grouped["n_rows"].where(
        grouped["n_rows"] > 0, np.nan
    )
    return grouped.reset_index().sort_values("university_id").reset_index(drop=True)