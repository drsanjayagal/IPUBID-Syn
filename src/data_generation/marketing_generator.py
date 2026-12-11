"""Dataset C — synthetic marketing campaigns at (campaign, channel, day) grain.

Conversion-rate semantics
-------------------------
``conversion_rate = conversions / max(impressions, 1)``, and
``converted = conversion_rate >= 0.10``. With realistic funnel rates this
threshold is unreachable at scale. Approximately 12% of rows are therefore
generated as **micro ultra-targeted campaigns** (50-300 impressions per day,
warm-list re-engagement) whose compressed funnel can reach 10%+. This is a
defensible pattern and preserves the declared positive rate without altering
the schema.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..utils.hashing import sha256_file
from ..utils.io_utils import read_csv, write_csv_atomic, write_json_atomic
from .schema import CAMPAIGN_TYPES, MARKETING_CAMPAIGNS, MARKETING_CHANNELS

# Channel base parameters for the "normal" (broad-reach) branch.
_CHANNEL_BASE_IMPRESSIONS: dict[str, float] = {
    "email": 800.0,
    "social_media": 60_000.0,
    "search": 8_000.0,
    "display": 100_000.0,
    "webinar": 1_200.0,
    "referral": 500.0,
}

# Funnel multipliers used to derive clicks/leads/applications from conversions
# in the normal branch.
_CHANNEL_CLICK_MULT: dict[str, float] = {
    "email": 45.0,
    "social_media": 800.0,
    "search": 90.0,
    "display": 1500.0,
    "webinar": 30.0,
    "referral": 20.0,
}
_CHANNEL_LEAD_MULT: dict[str, float] = {
    "email": 4.0,
    "social_media": 5.0,
    "search": 3.5,
    "display": 6.0,
    "webinar": 2.5,
    "referral": 1.8,
}
_CHANNEL_APP_MULT: dict[str, float] = {
    "email": 1.6,
    "social_media": 1.8,
    "search": 1.5,
    "display": 2.0,
    "webinar": 1.3,
    "referral": 1.1,
}

_HIGH_CONV_PROB = 0.12


def _make_normal_row(
    *,
    quality: float,
    budget_scale: float,
    channel: str,
    rng: np.random.Generator,
) -> dict:
    base_imp = _CHANNEL_BASE_IMPRESSIONS[channel]
    impressions = int(
        max(
            10,
            rng.gamma(shape=2.0, scale=base_imp / 2.0)
            * (0.5 + quality)
            * (0.5 + budget_scale),
        )
    )

    # Conversion rate: typically small; occasionally > 0.10 by chance.
    conv_rate = float(rng.beta(a=1.5, b=40.0))
    conversions = int(round(conv_rate * impressions))

    clicks = int(max(conversions * _CHANNEL_CLICK_MULT[channel] * rng.uniform(0.8, 1.2), conversions))
    clicks = min(clicks, impressions)  # can't click without impression
    leads = int(max(conversions * _CHANNEL_LEAD_MULT[channel] * rng.uniform(0.8, 1.2), conversions))
    leads = min(leads, clicks)
    applications = int(max(conversions * _CHANNEL_APP_MULT[channel] * rng.uniform(0.8, 1.2), conversions))
    applications = min(applications, leads)

    conv_rate_actual = conversions / max(impressions, 1)
    return {
        "impressions": impressions,
        "clicks": clicks,
        "leads": leads,
        "applications": applications,
        "conversions": conversions,
        "conversion_rate": conv_rate_actual,
    }


def _make_micro_row(*, rng: np.random.Generator) -> dict:
    """Micro ultra-targeted campaign row. Reaches >= 10% conversion rate."""
    impressions = int(rng.integers(50, 301))
    conv_rate = float(rng.uniform(0.10, 0.25))
    conversions = int(max(1, round(conv_rate * impressions)))

    # Compressed funnel — this is the "warm re-targeted list" case.
    clicks = int(max(conversions * rng.uniform(1.2, 1.8), conversions + 1))
    clicks = min(clicks, impressions)
    leads = int(max(conversions * rng.uniform(1.05, 1.25), conversions))
    leads = min(leads, clicks)
    applications = int(max(conversions * rng.uniform(1.0, 1.10), conversions))
    applications = min(applications, leads)

    return {
        "impressions": impressions,
        "clicks": clicks,
        "leads": leads,
        "applications": applications,
        "conversions": conversions,
        "conversion_rate": conversions / max(impressions, 1),
    }


def generate(
    *,
    profile: str,
    n_marketing: int,
    config: dict,
    rng: np.random.Generator,
    out_dir: Path,
    upstream: dict[str, Path] | None = None,
) -> dict:
    """Generate ``marketing_campaigns.csv`` and return a result descriptor."""
    if upstream is None or "universities" not in upstream:
        raise ValueError("marketing_generator requires upstream['universities'].")

    target = int(n_marketing)
    if target <= 0:
        raise ValueError(f"n_marketing must be positive, got {target}")

    uni_df = read_csv(upstream["universities"])
    if len(uni_df) == 0:
        raise ValueError("Upstream universities.csv is empty.")

    n_unis = len(uni_df)
    rows_per_uni = max(1, target // n_unis)

    start_date = pd.Timestamp("2023-01-01")
    total_days = 730  # two-year horizon

    records: list[dict] = []
    campaign_counter = 0

    for row_idx in range(n_unis):
        uni_id = str(uni_df.iloc[row_idx]["university_id"])
        quality = float(
            (
                uni_df.iloc[row_idx]["digital_maturity_score"]
                + uni_df.iloc[row_idx]["blockchain_readiness_score"]
            )
            / 2.0
        )
        budget_scale = float(uni_df.iloc[row_idx]["marketing_budget"]) / 1_000_000.0
        budget_scale = min(max(budget_scale, 0.0), 5.0)

        produced = 0
        while produced < rows_per_uni:
            campaign_counter += 1
            campaign_id = f"C-{campaign_counter:06d}"
            ctype = str(rng.choice(CAMPAIGN_TYPES, p=[0.30, 0.30, 0.30, 0.10]))
            n_channels = int(rng.integers(1, 4))
            channels = rng.choice(MARKETING_CHANNELS, size=n_channels, replace=False)
            duration = int(rng.integers(5, 60))
            start_day = int(rng.integers(0, max(1, total_days - duration)))
            campaign_start = start_date + pd.Timedelta(days=start_day)

            for channel in channels:
                for day_offset in range(duration):
                    if produced >= rows_per_uni:
                        break
                    date = campaign_start + pd.Timedelta(days=day_offset)

                    daily_budget = float(
                        np.clip(
                            rng.uniform(100.0, 5_000.0)
                            * (0.5 + quality)
                            * (0.5 + budget_scale),
                            100.0,
                            200_000.0,
                        )
                    )

                    if rng.random() < _HIGH_CONV_PROB:
                        funnel = _make_micro_row(rng=rng)
                    else:
                        funnel = _make_normal_row(
                            quality=quality,
                            budget_scale=budget_scale,
                            channel=str(channel),
                            rng=rng,
                        )

                    # ROI: revenue minus cost, normalized by cost.
                    revenue_per_conv = 50_000.0
                    attributed_revenue = (
                        funnel["conversions"]
                        * revenue_per_conv
                        * (0.7 + 0.6 * quality)
                    )
                    roi = (attributed_revenue - daily_budget) / max(daily_budget, 1.0)
                    roi = float(np.clip(roi, -1.0, 500.0))

                    records.append(
                        {
                            "campaign_id": campaign_id,
                            "university_id": uni_id,
                            "campaign_type": ctype,
                            "marketing_channel": str(channel),
                            "campaign_date": date,
                            "campaign_budget": daily_budget,
                            "impressions": int(funnel["impressions"]),
                            "clicks": int(funnel["clicks"]),
                            "leads": int(funnel["leads"]),
                            "applications": int(funnel["applications"]),
                            "conversions": int(funnel["conversions"]),
                            "conversion_rate": float(funnel["conversion_rate"]),
                            "campaign_roi": roi,
                            "converted": bool(funnel["conversion_rate"] >= 0.10),
                        }
                    )
                    produced += 1
                if produced >= rows_per_uni:
                    break

    df = pd.DataFrame.from_records(records)
    df["campaign_date"] = pd.to_datetime(df["campaign_date"])

    # Note: marketing_campaigns.campaign_roi has declared missingness at 0.01
    # in the dataset config. Cast to the nullable Float64 dtype before
    # assigning pd.NA so the operation works on every pandas version.
    miss_cfg = config.get("missingness", {}).get("columns", {})
    frac = float(miss_cfg.get("marketing_campaigns.campaign_roi", 0.0))
    if frac > 0:
        n_miss = int(round(len(df) * frac))
        if not isinstance(df["campaign_roi"].dtype, pd.api.extensions.ExtensionDtype):
            df["campaign_roi"] = df["campaign_roi"].astype("Float64")
        idx = rng.choice(len(df), size=n_miss, replace=False)
        df.loc[df.index[idx], "campaign_roi"] = pd.NA

    for col, dtype in MARKETING_CAMPAIGNS.dtype_map().items():
        df[col] = df[col].astype(dtype)

    out_path = Path(out_dir) / MARKETING_CAMPAIGNS.filename
    write_csv_atomic(df, out_path, float_format="%.6f")

    pos_rate = float(df["converted"].astype("Float64").astype(float).mean())
    meta = {
        "dataset": "marketing_campaigns",
        "profile": profile,
        "row_count": int(len(df)),
        "columns": list(df.columns),
        "grain": "campaign_channel_day",
        "checksum_sha256": sha256_file(out_path),
        "filename": MARKETING_CAMPAIGNS.filename,
        "observed_stats": {
            "converted_positive_rate": pos_rate,
            "conversion_rate_median": float(
                np.nanmedian(df["conversion_rate"].astype(float))
            ),
            "conversion_rate_mean": float(
                np.nanmean(df["conversion_rate"].astype(float))
            ),
            "target_converted_positive_rate": float(
                config.get("class_imbalance", {}).get(
                    "admission_conversion_positive_rate", 0.12
                )
            ),
            "high_conv_prob": _HIGH_CONV_PROB,
        },
        "config_fingerprint": {
            "high_conv_prob": _HIGH_CONV_PROB,
        },
    }
    meta_path = Path(out_dir) / "marketing_campaigns.meta.json"
    write_json_atomic(meta, meta_path)

    return {
        "dataset": "marketing_campaigns",
        "path": str(out_path),
        "row_count": int(len(df)),
        "checksum": meta["checksum_sha256"],
        "metadata_path": str(meta_path),
    }