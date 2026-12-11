"""Tokenomics evaluation metrics: adoption, velocity, concentration.

Concentration
-------------
- **Gini coefficient** of per-student net token balances. 0 = perfectly even,
  1 = one student holds everything.
- **Herfindahl-Hirschman Index (HHI)** of per-student net positive balances,
  on a 0-1 scale (fractional shares). The conventional HHI is the sum of
  squared shares; this function reports both the fractional HHI and the
  conventional 0-10000 scale.

Circulation velocity
--------------------
Defined as ``total tokens transacted / mean stock``, where stock is the
average of the per-student non-negative balances. This is a standard
velocity proxy and does not require a denominated time unit.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..utils.io_utils import read_csv

__all__ = [
    "adoption_rate",
    "circulation_velocity",
    "concentration_metrics",
    "full_evaluation",
]

_REQUIRED_COLS = {
    "university_id", "student_id", "token_tx_id",
    "token_amount", "token_circulation_delta",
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


def adoption_rate(
    tokens: pd.DataFrame | str | Path,
    students: pd.DataFrame | str | Path,
) -> pd.DataFrame:
    """Per-university adoption rate = unique participants / enrolled students."""
    tok = _load_tokens(tokens)
    stu = read_csv(students) if not isinstance(students, pd.DataFrame) else students.copy()
    if "student_id" not in stu.columns or "university_id" not in stu.columns:
        raise ValueError("students table must have student_id and university_id.")

    totals = stu.groupby("university_id")["student_id"].nunique()
    participants = tok.groupby("university_id")["student_id"].nunique()

    df = pd.DataFrame(
        {
            "n_students": totals,
            "n_participants": participants.reindex(totals.index).fillna(0).astype(int),
        }
    ).reset_index()
    df["adoption_rate"] = df["n_participants"] / df["n_students"].where(
        df["n_students"] > 0, np.nan
    )
    return df.sort_values("university_id").reset_index(drop=True)


def _gini(values: np.ndarray) -> float:
    """Return Gini coefficient for a non-negative 1-D array."""
    if values.size == 0:
        return float("nan")
    x = np.sort(np.abs(values).astype(float))
    n = x.size
    if x.sum() == 0:
        return 0.0
    index = np.arange(1, n + 1, dtype=float)
    return float((2.0 * np.sum(index * x) - (n + 1) * x.sum()) / (n * x.sum()))


def concentration_metrics(
    tokens: pd.DataFrame | str | Path,
) -> pd.DataFrame:
    """Per-university concentration of token holdings.

    Columns: ``university_id``, ``n_students_with_holdings``,
    ``gini_balance``, ``hhi_fractional``, ``hhi_classical``.

    HHI is computed over positive net balances; students with zero or
    negative balances are excluded from the share calculation because
    shares must be non-negative and sum to 1.
    """
    tok = _load_tokens(tokens)
    balances = tok.groupby(["university_id", "student_id"])[
        "token_circulation_delta"
    ].sum().rename("balance")

    rows: list[dict] = []
    for uid, sub in balances.groupby(level="university_id"):
        values = sub.to_numpy(dtype=float)
        positives = values[values > 0]
        if positives.size == 0:
            rows.append(
                {
                    "university_id": uid,
                    "n_students_with_holdings": 0,
                    "gini_balance": float("nan"),
                    "hhi_fractional": float("nan"),
                    "hhi_classical": float("nan"),
                }
            )
            continue
        shares = positives / positives.sum()
        hhi_fractional = float(np.sum(shares ** 2))
        rows.append(
            {
                "university_id": uid,
                "n_students_with_holdings": int(positives.size),
                "gini_balance": _gini(values),
                "hhi_fractional": hhi_fractional,
                "hhi_classical": hhi_fractional * 10_000.0,
            }
        )
    return pd.DataFrame(rows).sort_values("university_id").reset_index(drop=True)


def circulation_velocity(tokens: pd.DataFrame | str | Path) -> pd.DataFrame:
    """Per-university velocity = total transacted / mean positive balance."""
    tok = _load_tokens(tokens)
    total_amount = tok.groupby("university_id")["token_amount"].sum().rename(
        "total_transacted"
    )
    balances = tok.groupby(["university_id", "student_id"])[
        "token_circulation_delta"
    ].sum()
    mean_balance = (
        balances.groupby(level="university_id")
        .apply(lambda s: float(s[s > 0].mean()) if (s > 0).any() else float("nan"))
        .rename("mean_positive_balance")
    )
    df = pd.concat([total_amount, mean_balance], axis=1).reset_index()
    df["velocity"] = df["total_transacted"] / df["mean_positive_balance"].where(
        df["mean_positive_balance"] > 0, np.nan
    )
    return df.sort_values("university_id").reset_index(drop=True)


def full_evaluation(
    tokens: pd.DataFrame | str | Path,
    students: pd.DataFrame | str | Path,
) -> dict[str, pd.DataFrame]:
    """Bundle the four tokenomics evaluation outputs.

    Returns
    -------
    dict with keys ``adoption``, ``concentration``, ``velocity``, ``summary``.
    """
    adoption = adoption_rate(tokens, students)
    concentration = concentration_metrics(tokens)
    velocity = circulation_velocity(tokens)

    summary = pd.DataFrame(
        [
            {
                "n_universities": int(adoption["university_id"].nunique()),
                "mean_adoption_rate": float(adoption["adoption_rate"].mean()),
                "median_adoption_rate": float(adoption["adoption_rate"].median()),
                "mean_gini": float(concentration["gini_balance"].mean()),
                "mean_hhi_fractional": float(concentration["hhi_fractional"].mean()),
                "mean_velocity": float(velocity["velocity"].mean()),
            }
        ]
    )

    return {
        "adoption": adoption,
        "concentration": concentration,
        "velocity": velocity,
        "summary": summary,
    }