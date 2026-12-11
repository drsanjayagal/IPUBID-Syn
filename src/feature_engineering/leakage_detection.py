"""Leakage detection and target-aware post-outcome exclusion.

The schema declares role ``POST_OUTCOME`` for columns that are derived from
one or more TARGET columns. This module encodes the ancestor relation
between each dataset's targets and its post-outcome columns, so that when a
given target is being predicted, the correct downstream columns are excluded.

The relation is declared explicitly (not inferred from data) because it must
be reviewable and auditable. It matches the causal structure documented in
``docs/dataset_documentation.md`` and asserted by
``tests/test_data_generation.py``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..data_generation.schema import (
    ExperimentSchemaError,
    Role,
    get_spec,
)
from ..utils.io_utils import read_csv

__all__ = [
    "LeakageError",
    "LeakageReport",
    "detect_leakage",
    "assert_no_leakage",
    "_resolve_target_exclusions",
]


class LeakageError(RuntimeError):
    """Raised when a feature set violates leakage rules."""


# ---------------------------------------------------------------------------
# Target-aware post-outcome exclusion
# ---------------------------------------------------------------------------

# For each (dataset, target) pair, the set of POST_OUTCOME columns that must
# be excluded because they are downstream of that target. This mapping is
# the single source of truth for causal exclusion. It is asserted against
# the schema at import time.
_POST_OUTCOME_PARENTS: dict[tuple[str, str], frozenset[str]] = {
    # Predicting engagement: token_participation, loyalty_score, and
    # retention_status are all downstream of engagement.
    ("students", "engagement_score"): frozenset(
        {"token_participation", "loyalty_score", "retention_status"}
    ),
    # Predicting retention: retention is the most downstream variable.
    # token_participation and loyalty_score are legitimate predictors.
    ("students", "retention_status"): frozenset(),
    # Predicting loyalty: retention_status is downstream of loyalty.
    ("students", "loyalty_score"): frozenset({"retention_status"}),
    # Predicting token_participation: loyalty and retention are downstream.
    ("students", "token_participation"): frozenset(
        {"loyalty_score", "retention_status"}
    ),
    # Predicting conversion: all downstream funnel columns are excluded.
    ("marketing_campaigns", "converted"): frozenset(
        {"leads", "applications", "conversions", "conversion_rate", "campaign_roi"}
    ),
    # Predicting anomaly: anomaly_type is AUDIT role and handled separately.
    ("blockchain_transactions", "is_anomaly"): frozenset(),
    # Predicting DeFi risk: no post-outcome features declared.
    ("defi_transactions", "financial_risk_label"): frozenset(),
    # Predicting institutional performance: recommended_decision is downstream.
    ("institutional_decisions", "institutional_performance_score"): frozenset(
        {"recommended_decision"}
    ),
}


def _validate_mapping_against_schema() -> None:
    """Assert every entry in :data:`_POST_OUTCOME_PARENTS` is consistent.

    For each ``(dataset, target)`` pair:
    - the dataset must exist in the schema
    - the target must exist and have a TARGET or POST_OUTCOME role
    - every excluded column must have POST_OUTCOME role
    """
    for (dataset, target), excluded in _POST_OUTCOME_PARENTS.items():
        try:
            spec = get_spec(dataset)
        except ExperimentSchemaError as exc:
            raise RuntimeError(
                f"_POST_OUTCOME_PARENTS references unknown dataset '{dataset}'."
            ) from exc
        if not spec.has_column(target):
            raise RuntimeError(
                f"_POST_OUTCOME_PARENTS: target '{target}' not in '{dataset}'."
            )
        if spec.column(target).role not in (Role.TARGET, Role.POST_OUTCOME):
            raise RuntimeError(
                f"_POST_OUTCOME_PARENTS: target '{target}' in '{dataset}' "
                f"has role {spec.column(target).role.value}, expected "
                f"TARGET or POST_OUTCOME."
            )
        for col in excluded:
            if not spec.has_column(col):
                raise RuntimeError(
                    f"_POST_OUTCOME_PARENTS: '{col}' not in '{dataset}'."
                )
            if spec.column(col).role is not Role.POST_OUTCOME:
                raise RuntimeError(
                    f"_POST_OUTCOME_PARENTS: '{col}' in '{dataset}' has role "
                    f"{spec.column(col).role.value}, expected POST_OUTCOME."
                )


_validate_mapping_against_schema()


def _resolve_target_exclusions(
    dataset_name: str,
    target_name: str | None,
) -> frozenset[str]:
    """Return the set of post-outcome columns to exclude for this target.

    If ``target_name`` is ``None`` or the pair is not in the mapping,
    returns an empty frozenset. Callers that care about the "no entry"
    case should consult :data:`_POST_OUTCOME_PARENTS` directly.
    """
    if target_name is None:
        return frozenset()
    return _POST_OUTCOME_PARENTS.get((dataset_name, target_name), frozenset())


# ---------------------------------------------------------------------------
# Report types
# ---------------------------------------------------------------------------

@dataclass
class LeakageReport:
    dataset: str
    target: str | None
    n_features: int
    hard_failures: list[str] = field(default_factory=list)
    soft_warnings: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.hard_failures

    def as_dict(self) -> dict[str, Any]:
        return {
            "dataset": self.dataset,
            "target": self.target,
            "n_features": self.n_features,
            "passed": self.passed,
            "n_hard_failures": len(self.hard_failures),
            "n_soft_warnings": len(self.soft_warnings),
            "hard_failures": list(self.hard_failures),
            "soft_warnings": list(self.soft_warnings),
        }


# ---------------------------------------------------------------------------
# Core detection
# ---------------------------------------------------------------------------

def _load_if_needed(
    data: pd.DataFrame | str | Path | None,
) -> pd.DataFrame | None:
    if data is None:
        return None
    if isinstance(data, pd.DataFrame):
        return data
    return read_csv(data)


def _correlation_pair(
    df: pd.DataFrame,
    a: str,
    b: str,
) -> float:
    """Return absolute Pearson correlation, or NaN if not computable."""
    try:
        xa = pd.to_numeric(df[a], errors="coerce")
        xb = pd.to_numeric(df[b], errors="coerce")
    except Exception:
        return float("nan")
    mask = xa.notna() & xb.notna()
    if int(mask.sum()) < 3:
        return float("nan")
    if float(xa[mask].std()) == 0.0 or float(xb[mask].std()) == 0.0:
        return float("nan")
    corr = np.corrcoef(xa[mask].astype(float), xb[mask].astype(float))[0, 1]
    if np.isnan(corr):
        return float("nan")
    return float(abs(corr))


def detect_leakage(
    *,
    dataset_name: str,
    feature_names: tuple[str, ...] | list[str],
    target: str | None = None,
    data: pd.DataFrame | str | Path | None = None,
    correlation_threshold: float = 0.98,
    target_derived_threshold: float = 0.999,
) -> LeakageReport:
    """Return a :class:`LeakageReport` for the given feature set.

    Hard failures (abort the fit):

    - Target column present in features.
    - Any AUDIT-role column present in features.
    - Any IDENTIFIER-role column present in features.
    - Any POST_OUTCOME column that is downstream of ``target`` present in
      features (see :data:`_POST_OUTCOME_PARENTS`).
    - Any feature whose correlation with the target exceeds
      ``target_derived_threshold`` **and** the pair is not a legitimate
      categorical/numeric relationship (i.e. target-derived duplicate).

    Soft warnings (logged, not raised):

    - Any pair of feature columns whose correlation exceeds
      ``correlation_threshold``.

    Parameters
    ----------
    dataset_name:
        Dataset key into the schema.
    feature_names:
        Names of the columns used as features.
    target:
        Target column name, or ``None`` if no target (unsupervised).
    data:
        Optional DataFrame to compute correlations. If ``None``, the
        correlation-based checks are skipped and reported as soft warnings.
    correlation_threshold:
        Threshold for the near-duplicate feature warning. Default 0.98.
    target_derived_threshold:
        Threshold for the target-derived-duplicate hard failure.
        Default 0.999.
    """
    spec = get_spec(dataset_name)
    feature_list = list(feature_names)
    report = LeakageReport(
        dataset=dataset_name, target=target, n_features=len(feature_list)
    )

    # ---- hard: role checks -------------------------------------------
    if target is not None and target in feature_list:
        report.hard_failures.append(
            f"Target '{target}' present in feature set."
        )

    excluded_post_outcome = _resolve_target_exclusions(dataset_name, target)
    for col in feature_list:
        if not spec.has_column(col):
            report.hard_failures.append(
                f"Feature '{col}' not declared in schema for '{dataset_name}'."
            )
            continue
        role = spec.column(col).role
        if role is Role.AUDIT:
            report.hard_failures.append(
                f"AUDIT column '{col}' present in feature set."
            )
        elif role is Role.IDENTIFIER:
            report.hard_failures.append(
                f"IDENTIFIER column '{col}' present in feature set."
            )
        elif role is Role.TARGET:
            report.hard_failures.append(
                f"TARGET column '{col}' present in feature set."
            )
        elif role is Role.POST_OUTCOME:
            if col in excluded_post_outcome:
                report.hard_failures.append(
                    f"POST_OUTCOME column '{col}' is downstream of target "
                    f"'{target}' and must be excluded."
                )
            else:
                report.soft_warnings.append(
                    f"POST_OUTCOME column '{col}' used as feature; "
                    f"this is permitted only because the current target "
                    f"'{target}' does not have '{col}' as a descendant."
                )

    # ---- soft: near-duplicate feature pairs -------------------------
    # ---- hard: target-derived duplicate -----------------------------
    df = _load_if_needed(data)
    if df is not None and len(feature_list) >= 2:
        present_features = [c for c in feature_list if c in df.columns]
        # Target correlation check.
        if target is not None and target in df.columns:
            for col in present_features:
                corr = _correlation_pair(df, col, target)
                if not np.isnan(corr) and corr >= target_derived_threshold:
                    report.hard_failures.append(
                        f"Feature '{col}' has |correlation|={corr:.4f} with "
                        f"target '{target}', exceeding "
                        f"target_derived_threshold={target_derived_threshold}. "
                        f"Likely target-derived duplicate."
                    )
        # Near-duplicate feature pairs.
        n = len(present_features)
        for i in range(n):
            for j in range(i + 1, n):
                a, b = present_features[i], present_features[j]
                corr = _correlation_pair(df, a, b)
                if not np.isnan(corr) and corr >= correlation_threshold:
                    report.soft_warnings.append(
                        f"Features '{a}' and '{b}' have |correlation|="
                        f"{corr:.4f} > {correlation_threshold}."
                    )
    elif df is None:
        report.soft_warnings.append(
            "Correlation checks skipped because no DataFrame was supplied."
        )

    return report


def assert_no_leakage(report: LeakageReport) -> None:
    """Raise :class:`LeakageError` if the report has any hard failure."""
    if report.passed:
        return
    raise LeakageError(
        f"Leakage detected for dataset '{report.dataset}' target "
        f"'{report.target}': " + "; ".join(report.hard_failures)
    )