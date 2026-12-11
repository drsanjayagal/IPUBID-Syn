"""DeFi analytics for IPUBID-Syn.

Every function:

- accepts a DataFrame or path to a CSV,
- returns a DataFrame or dict of DataFrames,
- is deterministic given its input,
- never uses ``financial_risk_label`` (E5's target) or ``transaction_anomaly``
  (audit) as a feature. Those columns are only accessed by the experiment
  layer when constructing train/test labels.

The ``risk_engine`` enforces the feature allowlist structurally, not by
convention, so this package cannot accidentally leak.
"""

from __future__ import annotations

from .liquidity_analysis import (
    collateral_distribution,
    liquidity_summary,
    volatility_summary,
)
from .risk_engine import (
    FEATURE_COLUMNS,
    engineered_features,
    feature_columns,
    rule_based_risk_score,
    threshold_features,
)
from .anomaly_analysis import (
    AnomalyDetectorProtocol,
    anomaly_scores_and_labels,
    score_distribution,
)
from .defi_evaluation import (
    calibration_table,
    classification_metrics,
    risk_evaluation_report,
)

__all__ = [
    # liquidity
    "liquidity_summary",
    "volatility_summary",
    "collateral_distribution",
    # risk
    "FEATURE_COLUMNS",
    "feature_columns",
    "engineered_features",
    "rule_based_risk_score",
    "threshold_features",
    # anomaly
    "AnomalyDetectorProtocol",
    "anomaly_scores_and_labels",
    "score_distribution",
    # evaluation
    "classification_metrics",
    "calibration_table",
    "risk_evaluation_report",
]