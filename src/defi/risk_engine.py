"""Feature engineering and rule-based baseline for E5 (DeFi risk).

The feature allowlist is hardcoded and asserted against the schema at import
time. If the schema's FEATURE-role columns for ``defi_transactions`` change,
this module's import will raise, which is the intended failure mode: it
prevents silent drift between the schema and the model.

The rule-based risk score is not a model. It is a transparent linear
combination of the allowlist used as a baseline in E5's model comparison
table, and it is the score the SHAP analysis in E6 compares against.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..data_generation.schema import DEFI_TRANSACTIONS, Role
from ..utils.io_utils import read_csv

__all__ = [
    "FEATURE_COLUMNS",
    "feature_columns",
    "engineered_features",
    "rule_based_risk_score",
    "threshold_features",
]

# The hardcoded allowlist. Asserted against the schema at import time.
FEATURE_COLUMNS: tuple[str, ...] = (
    "transaction_amount",
    "liquidity_score",
    "volatility_index",
    "collateral_ratio",
    "lending_activity",
    "repayment_status",
    "smart_contract_risk",
)

# Columns forbidden as features: E5 target and audit label.
_FORBIDDEN = frozenset({"financial_risk_label", "transaction_anomaly"})


def _assert_allowlist_is_schema_compliant() -> None:
    spec = DEFI_TRANSACTIONS
    for col in FEATURE_COLUMNS:
        if not spec.has_column(col):
            raise RuntimeError(
                f"FEATURE_COLUMNS contains '{col}' which is not in the schema "
                f"for {spec.name}."
            )
        if spec.column(col).role is not Role.FEATURE:
            raise RuntimeError(
                f"FEATURE_COLUMNS contains '{col}' whose schema role is "
                f"{spec.column(col).role.value}, not FEATURE."
            )
    for col in FEATURE_COLUMNS:
        if col in _FORBIDDEN:
            raise RuntimeError(
                f"Forbidden column '{col}' present in FEATURE_COLUMNS."
            )


_assert_allowlist_is_schema_compliant()


def feature_columns() -> tuple[str, ...]:
    """Return the tuple of allowed feature column names."""
    return FEATURE_COLUMNS


def _load(data: pd.DataFrame | str | Path) -> pd.DataFrame:
    if isinstance(data, pd.DataFrame):
        df = data.copy()
    else:
        df = read_csv(data)
    missing = set(FEATURE_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"defi data missing feature columns: {sorted(missing)}")
    return df


def engineered_features(data: pd.DataFrame | str | Path) -> pd.DataFrame:
    """Return a numeric feature matrix for E5.

    - ``repayment_status`` is one-hot encoded with three columns:
      ``repayment_repaid``, ``repayment_outstanding``, ``repayment_defaulted``.
    - ``collateral_ratio`` is normalized to [0, 1] as
      ``(collateral_ratio - 1.05) / (3.00 - 1.05)``, clipped.
    - ``transaction_amount`` is log1p-transformed.
    - All other allowed numeric columns are passed through unchanged.

    Column order is stable and matches ``engineered_features(...).columns``.
    """
    df = _load(data)
    out = pd.DataFrame(index=df.index)

    out["log_transaction_amount"] = np.log1p(
        df["transaction_amount"].astype(float).clip(lower=0)
    )
    out["liquidity_score"] = df["liquidity_score"].astype(float)
    out["volatility_index"] = df["volatility_index"].astype(float)
    out["collateral_ratio"] = df["collateral_ratio"].astype(float)
    out["collateral_norm"] = (
        (out["collateral_ratio"] - 1.05) / (3.00 - 1.05)
    ).clip(0.0, 1.0)
    out["lending_activity"] = df["lending_activity"].astype(float)
    out["smart_contract_risk"] = df["smart_contract_risk"].astype(float)

    status = df["repayment_status"].astype(str)
    out["repayment_repaid"] = (status == "repaid").astype(float)
    out["repayment_outstanding"] = (status == "outstanding").astype(float)
    out["repayment_defaulted"] = (status == "defaulted").astype(float)

    return out


def threshold_features(data: pd.DataFrame | str | Path) -> pd.DataFrame:
    """Return boolean threshold flags for interpretable diagnostics.

    Columns:
        - ``low_liquidity``  : liquidity_score < 0.30
        - ``high_volatility``: volatility_index > 0.70
        - ``collateral_breach``: collateral_ratio < 1.20
        - ``high_contract_risk``: smart_contract_risk > 0.70
        - ``defaulted``: repayment_status == "defaulted"
    """
    df = _load(data)
    return pd.DataFrame(
        {
            "low_liquidity": (df["liquidity_score"].astype(float) < 0.30),
            "high_volatility": (df["volatility_index"].astype(float) > 0.70),
            "collateral_breach": (df["collateral_ratio"].astype(float) < 1.20),
            "high_contract_risk": (df["smart_contract_risk"].astype(float) > 0.70),
            "defaulted": (df["repayment_status"].astype(str) == "defaulted"),
        }
    )


def rule_based_risk_score(data: pd.DataFrame | str | Path) -> pd.Series:
    """Transparent linear score used as a baseline in E5 and E6.

    Score = 1.0 * (1 - liquidity_norm)
          + 1.2 * volatility_index
          + 0.8 * (1 - collateral_norm)
          + 0.5 * (1 - lending_activity)
          + 1.0 * smart_contract_risk
          + 0.3 * (repayment_status == "defaulted")

    This mirrors the generator's latent score *without* the noise and the
    anomaly-induced uplift, so it is a fair baseline: the model can only
    beat it if it captures the noise and the anomaly structure.
    """
    df = _load(data)
    liq = df["liquidity_score"].astype(float).clip(0, 1)
    vol = df["volatility_index"].astype(float).clip(0, 1)
    coll = df["collateral_ratio"].astype(float)
    coll_norm = ((coll - 1.05) / (3.00 - 1.05)).clip(0.0, 1.0)
    lend = df["lending_activity"].astype(float).clip(0, 1)
    scr = df["smart_contract_risk"].astype(float).clip(0, 1)
    defaulted = (df["repayment_status"].astype(str) == "defaulted").astype(float)

    score = (
        1.0 * (1.0 - liq)
        + 1.2 * vol
        + 0.8 * (1.0 - coll_norm)
        + 0.5 * (1.0 - lend)
        + 1.0 * scr
        + 0.3 * defaulted
    )
    return score.rename("rule_risk_score")