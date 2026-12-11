"""Dataset B — synthetic student behavioural profiles."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..utils.hashing import sha256_file
from ..utils.io_utils import read_csv, write_csv_atomic, write_json_atomic
from .schema import ACADEMIC_PROGRAMS, ADMISSION_CHANNELS, STUDENTS

# Admission-channel mixing proportions.
_CHANNEL_WEIGHTS: tuple[float, ...] = (0.50, 0.30, 0.05, 0.10, 0.05)


def _nullable_copy(series: pd.Series) -> pd.Series:
    """Return a copy of ``series`` cast to a nullable pandas dtype.

    Plain numpy dtypes (``bool``, ``int64``, ``float64``) cannot store
    ``pd.NA``; assigning ``pd.NA`` to them raises ``LossySetitemError`` on
    modern pandas. This helper returns an equivalent Series using the
    matching pandas nullable dtype (``boolean``, ``Int64``, ``Float64``,
    ``string``) so that NA assignment works.

    Any dtype that is already a pandas extension dtype is returned unchanged.
    """
    if isinstance(series.dtype, pd.api.extensions.ExtensionDtype):
        return series
    if pd.api.types.is_bool_dtype(series):
        return series.astype("boolean")
    if pd.api.types.is_integer_dtype(series):
        return series.astype("Int64")
    if pd.api.types.is_float_dtype(series):
        return series.astype("Float64")
    if pd.api.types.is_object_dtype(series):
        return series.astype("string")
    return series


def _apply_missingness(
    df: pd.DataFrame,
    dataset_name: str,
    config: dict,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Zero out nullable columns per the ``missingness`` block of the config.

    Columns are cast to a nullable pandas dtype before assignment so that
    ``pd.NA`` can be stored. See :func:`_nullable_copy`.
    """
    cfg = config.get("missingness", {})
    if not cfg.get("enabled", False):
        return df
    for col_key, frac in (cfg.get("columns") or {}).items():
        ds, _, col = col_key.partition(".")
        if ds != dataset_name or col not in df.columns:
            continue
        n_miss = int(round(len(df) * float(frac)))
        if n_miss <= 0:
            continue
        df[col] = _nullable_copy(df[col])
        idx = rng.choice(len(df), size=n_miss, replace=False)
        df.loc[df.index[idx], col] = pd.NA
    return df


def generate(
    *,
    profile: str,
    n_students: int,
    config: dict,
    rng: np.random.Generator,
    out_dir: Path,
    upstream: dict[str, Path] | None = None,
) -> dict:
    """Generate ``students.csv`` and return a result descriptor."""
    if upstream is None or "universities" not in upstream:
        raise ValueError("student_generator requires upstream['universities'].")

    n = int(n_students)
    if n <= 0:
        raise ValueError(f"n_students must be positive, got {n}")

    uni_df = read_csv(upstream["universities"])
    if len(uni_df) == 0:
        raise ValueError("Upstream universities.csv is empty.")

    noise_cfg = config.get("noise", {})
    eng_sd = float(noise_cfg.get("engagement_score_sd", 0.06))
    loy_sd = float(noise_cfg.get("loyalty_score_sd", 0.05))

    # University assignment: weighted by enrollment capacity.
    weights = uni_df["enrollment_capacity"].to_numpy(dtype=float)
    weights = weights / weights.sum()
    uni_idx = rng.choice(len(uni_df), size=n, p=weights)

    # University readiness proxy: observable columns only (no latent).
    uni_readiness = (
        (
            uni_df["digital_maturity_score"]
            + uni_df["blockchain_readiness_score"]
            + uni_df["institutional_engagement_score"]
        )
        / 3.0
    ).to_numpy(dtype=float)
    readiness_per_student = uni_readiness[uni_idx]

    # Student-level latent.
    student_latent = rng.normal(0.0, 1.0, size=n)

    # Engagement: logistic transform, clipped to [0, 1].
    logit_eng = -0.5 + 2.0 * (readiness_per_student - 0.5) + 0.8 * student_latent
    engagement = 1.0 / (1.0 + np.exp(-logit_eng))
    engagement = np.clip(engagement + rng.normal(0.0, eng_sd, size=n), 0.0, 1.0)

    # Digital behaviour: Poisson, mean increasing in engagement.
    website_visits = rng.poisson(lam=5.0 + 100.0 * engagement, size=n)
    campaign_interactions = rng.poisson(lam=1.0 + 20.0 * engagement, size=n)

    programs = rng.choice(ACADEMIC_PROGRAMS, size=n)
    study_years = rng.integers(1, 5, size=n)
    channel_idx = rng.choice(len(ADMISSION_CHANNELS), size=n, p=_CHANNEL_WEIGHTS)
    channels = np.array([ADMISSION_CHANNELS[i] for i in channel_idx], dtype=object)

    # Application completion and scholarship interest.
    app_completion = rng.random(n) < (0.20 + 0.60 * engagement)
    merit_flag = channels == "merit"
    scholarship_interest = rng.random(n) < (0.15 + 0.30 * merit_flag.astype(float))

    # Post-outcome 1: token participation — super-linear in engagement.
    token_participation = rng.poisson(lam=50.0 * engagement ** 2, size=n)

    # Post-outcome 2: loyalty score — composite of engagement and tokens.
    token_norm = np.clip(token_participation / 50.0, 0.0, 1.0)
    loyalty = np.clip(
        0.60 * engagement + 0.40 * token_norm + rng.normal(0.0, loy_sd, size=n),
        0.0,
        1.0,
    )

    # Post-outcome 3: retention — Bernoulli of a logistic function of
    # engagement and loyalty. Base intercept 1.2 gives ~78% expected positive.
    logit_ret = 2.0 * (engagement - 0.5) + 1.5 * (loyalty - 0.5) + 1.2
    ret_prob = 1.0 / (1.0 + np.exp(-logit_ret))
    retention = rng.random(n) < ret_prob

    student_ids = [f"S-{i + 1:06d}" for i in range(n)]

    df = pd.DataFrame(
        {
            "student_id": student_ids,
            "university_id": uni_df["university_id"].to_numpy()[uni_idx],
            "academic_program": programs,
            "study_year": study_years,
            "admission_channel": channels,
            "engagement_score": np.round(engagement, 6),
            "website_visits": website_visits,
            "campaign_interactions": campaign_interactions,
            "application_completion": app_completion,
            "scholarship_interest": scholarship_interest,
            "token_participation": token_participation,
            "loyalty_score": np.round(loyalty, 6),
            "retention_status": retention,
        }
    )

    df = _apply_missingness(df, "students", config, rng)

    for col, dtype in STUDENTS.dtype_map().items():
        df[col] = df[col].astype(dtype)

    out_path = Path(out_dir) / STUDENTS.filename
    write_csv_atomic(df, out_path, float_format="%.6f")

    meta = {
        "dataset": "students",
        "profile": profile,
        "row_count": int(len(df)),
        "columns": list(df.columns),
        "checksum_sha256": sha256_file(out_path),
        "filename": STUDENTS.filename,
        "observed_stats": {
            "engagement_mean": float(np.nanmean(df["engagement_score"].astype(float))),
            "retention_positive_rate": float(
                np.nanmean(df["retention_status"].astype("Float64").astype(float))
            ),
            "loyalty_mean": float(np.nanmean(df["loyalty_score"].astype(float))),
        },
        "config_fingerprint": {
            "engagement_score_sd": eng_sd,
            "loyalty_score_sd": loy_sd,
            "channel_weights": list(_CHANNEL_WEIGHTS),
        },
    }
    meta_path = Path(out_dir) / "students.meta.json"
    write_json_atomic(meta, meta_path)

    return {
        "dataset": "students",
        "path": str(out_path),
        "row_count": int(len(df)),
        "checksum": meta["checksum_sha256"],
        "metadata_path": str(meta_path),
    }