"""Reward scheme analytics.

All aggregations are descriptive. No statistical test is performed here;
formal inference is Phase 8. Effectiveness-by-type and effectiveness-by-year
are for the E4 descriptive table; they are not used to select features.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..utils.io_utils import read_csv

__all__ = [
    "effectiveness_by_type",
    "effectiveness_by_study_year",
    "reward_to_participation_ratio",
]

_REQUIRED_COLS = {
    "token_tx_id", "university_id", "student_id", "transaction_type",
    "token_amount", "reward_effectiveness", "participation_channel",
}


def _load_tokens(data: pd.DataFrame | str | Path) -> pd.DataFrame:
    if isinstance(data, pd.DataFrame):
        df = data.copy()
    else:
        df = read_csv(data)
    missing = _REQUIRED_COLS - set(df.columns)
    if missing:
        raise ValueError(f"token data missing columns: {sorted(missing)}")
    return df


def effectiveness_by_type(data: pd.DataFrame | str | Path) -> pd.DataFrame:
    """Effectiveness distribution per transaction type.

    Columns: transaction_type, n, mean, std, p25, median, p75.
    """
    df = _load_tokens(data)
    df["_eff"] = df["reward_effectiveness"].astype("Float64").astype(float)
    grouped = df.groupby("transaction_type", dropna=False).agg(
        n=("transaction_type", "size"),
        mean=("_eff", "mean"),
        std=("_eff", "std"),
        p25=("_eff", lambda s: s.quantile(0.25)),
        median=("_eff", "median"),
        p75=("_eff", lambda s: s.quantile(0.75)),
    )
    return grouped.reset_index().sort_values("transaction_type").reset_index(drop=True)


def effectiveness_by_study_year(
    tokens: pd.DataFrame | str | Path,
    students: pd.DataFrame | str | Path,
) -> pd.DataFrame:
    """Effectiveness distribution joined to student study year.

    Parameters
    ----------
    tokens:
        Token transactions.
    students:
        Student table with ``student_id`` and ``study_year``.
    """
    tok = _load_tokens(tokens)
    stu = read_csv(students) if not isinstance(students, pd.DataFrame) else students.copy()
    if "student_id" not in stu.columns or "study_year" not in stu.columns:
        raise ValueError("students table must have student_id and study_year.")

    joined = tok.merge(
        stu[["student_id", "study_year"]],
        on="student_id",
        how="left",
    )
    joined["_eff"] = joined["reward_effectiveness"].astype("Float64").astype(float)
    grouped = joined.groupby("study_year", dropna=False).agg(
        n=("study_year", "size"),
        mean_effectiveness=("_eff", "mean"),
        std_effectiveness=("_eff", "std"),
        median_effectiveness=("_eff", "median"),
    )
    return grouped.reset_index().sort_values("study_year").reset_index(drop=True)


def reward_to_participation_ratio(data: pd.DataFrame | str | Path) -> pd.DataFrame:
    """Per-student ratio of reward tokens to total token activity.

    Reward types are ``reward_allocation``, ``referral_reward``, and
    ``loyalty_participation``. Participation types are everything else
    (``issuance``, ``redemption``).

    Returns one row per (university_id, student_id), with
    ``reward_ratio`` in [0, 1] and ``n_transactions``.
    """
    df = _load_tokens(data)
    reward_types = {"reward_allocation", "referral_reward", "loyalty_participation"}
    df = df.assign(
        _is_reward=df["transaction_type"].astype(str).isin(reward_types).astype(int),
        _amount=df["token_amount"].astype(float),
    )
    df["_reward_amount"] = df["_amount"] * df["_is_reward"]

    grouped = df.groupby(["university_id", "student_id"], dropna=False).agg(
        reward_amount=("_reward_amount", "sum"),
        total_amount=("_amount", "sum"),
        n_transactions=("token_tx_id", "size"),
    )
    grouped["reward_ratio"] = (
        grouped["reward_amount"] / grouped["total_amount"].where(
            grouped["total_amount"] > 0, np.nan
        )
    )
    return grouped.reset_index().sort_values(
        ["university_id", "student_id"]
    ).reset_index(drop=True)