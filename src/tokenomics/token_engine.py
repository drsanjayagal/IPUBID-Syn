"""Token flow accounting.

Reconciliation identity
-----------------------
For a valid ``token_transactions.csv``:

    sum(token_circulation_delta)
        == sum(token_amount where transaction_type != 'redemption')
         - sum(token_amount where transaction_type == 'redemption')

i.e. the signed sum of deltas equals positive contributions minus
redemptions. This is the identity asserted by the token generator's
metadata and by ``tests/test_data_generation.py``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ..utils.io_utils import read_csv

__all__ = [
    "ReconciliationReport",
    "reconcile",
    "token_type_totals",
    "circulation_series",
    "per_student_balances",
]

_REQUIRED_COLS = {
    "token_tx_id", "university_id", "student_id", "transaction_type",
    "token_amount", "transaction_timestamp", "token_circulation_delta",
}

_POSITIVE_TYPES = frozenset(
    {"issuance", "reward_allocation", "referral_reward", "loyalty_participation"}
)
_NEGATIVE_TYPES = frozenset({"redemption"})


def _load(data: pd.DataFrame | str | Path) -> pd.DataFrame:
    if isinstance(data, pd.DataFrame):
        df = data.copy()
    else:
        df = read_csv(data, parse_dates=["transaction_timestamp"])
    missing = _REQUIRED_COLS - set(df.columns)
    if missing:
        raise ValueError(f"token data missing columns: {sorted(missing)}")
    if not pd.api.types.is_datetime64_any_dtype(df["transaction_timestamp"]):
        df["transaction_timestamp"] = pd.to_datetime(df["transaction_timestamp"])
    return df


@dataclass(frozen=True)
class ReconciliationReport:
    """Result of :func:`reconcile`."""

    passed: bool
    total_positive: float
    total_redemption: float
    expected_net: float
    observed_net: float
    absolute_error: float
    tolerance: float
    n_transactions: int

    def as_dict(self) -> dict:
        return {
            "passed": self.passed,
            "total_positive": self.total_positive,
            "total_redemption": self.total_redemption,
            "expected_net": self.expected_net,
            "observed_net": self.observed_net,
            "absolute_error": self.absolute_error,
            "tolerance": self.tolerance,
            "n_transactions": self.n_transactions,
        }


def reconcile(
    data: pd.DataFrame | str | Path,
    *,
    tolerance: float = 1e-3,
) -> ReconciliationReport:
    """Verify the token circulation identity.

    ``tolerance`` is an absolute-error bound in tokens. The default 0.001
    is far below any meaningful token quantity and safely above float64
    round-off for realistic dataset sizes.
    """
    df = _load(data)

    amounts = df["token_amount"].astype(float)
    deltas = df["token_circulation_delta"].astype(float)
    types = df["transaction_type"].astype(str)

    pos_mask = types.isin(_POSITIVE_TYPES)
    neg_mask = types.isin(_NEGATIVE_TYPES)
    unexpected = ~(pos_mask | neg_mask)
    if unexpected.any():
        bad_types = sorted(types[unexpected].unique().tolist())
        raise ValueError(
            f"Unrecognised token transaction types: {bad_types}"
        )

    total_positive = float(amounts[pos_mask].sum())
    total_redemption = float(amounts[neg_mask].sum())
    expected_net = total_positive - total_redemption
    observed_net = float(deltas.sum())
    error = abs(expected_net - observed_net)

    return ReconciliationReport(
        passed=error <= tolerance,
        total_positive=total_positive,
        total_redemption=total_redemption,
        expected_net=expected_net,
        observed_net=observed_net,
        absolute_error=error,
        tolerance=tolerance,
        n_transactions=int(len(df)),
    )


def token_type_totals(data: pd.DataFrame | str | Path) -> pd.DataFrame:
    """Return per-transaction-type totals and count.

    Columns: transaction_type, n, total_amount, net_delta, mean_effectiveness
    (the last is NaN if the ``reward_effectiveness`` column is absent).
    """
    df = _load(data)
    if "reward_effectiveness" in df.columns:
        eff = df["reward_effectiveness"].astype("Float64").astype(float)
        df = df.assign(_eff=eff)
    else:
        df = df.assign(_eff=np.nan)

    grouped = df.groupby("transaction_type", dropna=False).agg(
        n=("transaction_type", "size"),
        total_amount=("token_amount", "sum"),
        net_delta=("token_circulation_delta", "sum"),
        mean_effectiveness=("_eff", "mean"),
    )
    return grouped.reset_index().sort_values("transaction_type").reset_index(drop=True)


def circulation_series(
    data: pd.DataFrame | str | Path,
    *,
    freq: str = "W",
) -> pd.DataFrame:
    """Cumulative circulating tokens per university over time.

    Parameters
    ----------
    freq:
        pandas resampling frequency (``"D"``, ``"W"``, ``"MS"``).

    Returns
    -------
    DataFrame with columns ``university_id``, ``timestamp``, ``cumulative``.
    """
    df = _load(data)
    df = df.sort_values("transaction_timestamp").reset_index(drop=True)

    rows: list[pd.DataFrame] = []
    for uid, sub in df.groupby("university_id", sort=True):
        series = (
            sub.set_index("transaction_timestamp")["token_circulation_delta"]
            .astype(float)
            .resample(freq)
            .sum()
            .cumsum()
        )
        rows.append(
            pd.DataFrame(
                {
                    "university_id": uid,
                    "timestamp": series.index,
                    "cumulative": series.values,
                }
            )
        )
    if not rows:
        return pd.DataFrame(columns=["university_id", "timestamp", "cumulative"])
    return pd.concat(rows, ignore_index=True)


def per_student_balances(data: pd.DataFrame | str | Path) -> pd.DataFrame:
    """Net token balance per (university, student).

    Columns: ``university_id``, ``student_id``, ``net_balance``,
    ``n_transactions``. Students with no transactions do not appear.
    """
    df = _load(data)
    grouped = df.groupby(["university_id", "student_id"], dropna=False).agg(
        net_balance=("token_circulation_delta", "sum"),
        n_transactions=("token_tx_id", "size"),
    )
    return grouped.reset_index().sort_values(
        ["university_id", "student_id"]
    ).reset_index(drop=True)