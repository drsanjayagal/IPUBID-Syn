"""Weighted scoring and TOPSIS over the eight domain features.

Domain columns
--------------
The eight feature columns of ``institutional_decisions`` are grouped by
whether higher is better or lower is better:

- **Benefit** (higher is better): ``marketing_efficiency``, ``engagement_index``,
  ``blockchain_trust_score``, ``token_adoption_rate``,
  ``admission_conversion_probability``, ``retention_probability``.
- **Cost** (lower is better): ``financial_risk_score``, ``fraud_probability``.

These groupings are declared here so callers cannot silently invert a column.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = [
    "DOMAIN_COLUMNS",
    "DEFAULT_BENEFIT_COLUMNS",
    "DEFAULT_COST_COLUMNS",
    "weighted_score",
    "topsis_rank",
]


DOMAIN_COLUMNS: tuple[str, ...] = (
    "marketing_efficiency",
    "engagement_index",
    "blockchain_trust_score",
    "token_adoption_rate",
    "financial_risk_score",
    "fraud_probability",
    "admission_conversion_probability",
    "retention_probability",
)

DEFAULT_BENEFIT_COLUMNS: tuple[str, ...] = (
    "marketing_efficiency",
    "engagement_index",
    "blockchain_trust_score",
    "token_adoption_rate",
    "admission_conversion_probability",
    "retention_probability",
)

DEFAULT_COST_COLUMNS: tuple[str, ...] = (
    "financial_risk_score",
    "fraud_probability",
)


def _validate_inputs(
    df: pd.DataFrame,
    *,
    benefit_columns: tuple[str, ...],
    cost_columns: tuple[str, ...],
    weights: dict[str, float] | None,
) -> None:
    used = list(benefit_columns) + list(cost_columns)
    if not used:
        raise ValueError("At least one benefit or cost column must be specified.")
    missing = [c for c in used if c not in df.columns]
    if missing:
        raise KeyError(f"Columns missing from df: {missing}.")
    if weights is not None:
        missing_w = [c for c in used if c not in weights]
        if missing_w:
            raise KeyError(f"weights missing entries for: {missing_w}.")
        for c in used:
            if weights[c] < 0:
                raise ValueError(f"weight for '{c}' must be >= 0, got {weights[c]}.")
        total = sum(weights[c] for c in used)
        if total <= 0:
            raise ValueError("Weights must sum to a positive number.")


def _resolve_weights(
    *,
    benefit_columns: tuple[str, ...],
    cost_columns: tuple[str, ...],
    weights: dict[str, float] | None,
) -> dict[str, float]:
    used = list(benefit_columns) + list(cost_columns)
    if weights is not None:
        total = sum(weights[c] for c in used)
        return {c: float(weights[c]) / total for c in used}
    uniform = 1.0 / len(used)
    return {c: uniform for c in used}


def weighted_score(
    df: pd.DataFrame,
    *,
    benefit_columns: tuple[str, ...] = DEFAULT_BENEFIT_COLUMNS,
    cost_columns: tuple[str, ...] = DEFAULT_COST_COLUMNS,
    weights: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Return ``df`` with a ``weighted_score`` column added.

    The score is computed as:

        score_i = sum_f w_f * (benefit: x_if; cost: 1 - x_if)

    All eight domain features are already on [0, 1], so ``1 - x`` is a valid
    cost invert.

    Parameters
    ----------
    weights:
        Per-column weights. Any non-negative values; normalized internally
        to sum to 1. If ``None``, uniform weights across the used columns.
    """
    _validate_inputs(
        df,
        benefit_columns=benefit_columns,
        cost_columns=cost_columns,
        weights=weights,
    )
    normalized = _resolve_weights(
        benefit_columns=benefit_columns, cost_columns=cost_columns, weights=weights
    )

    out = df.copy()
    score = np.zeros(len(out), dtype=float)
    for c in benefit_columns:
        v = out[c].astype(float).clip(0.0, 1.0).to_numpy()
        score += normalized[c] * v
    for c in cost_columns:
        v = out[c].astype(float).clip(0.0, 1.0).to_numpy()
        score += normalized[c] * (1.0 - v)
    out["weighted_score"] = score
    return out


def topsis_rank(
    df: pd.DataFrame,
    *,
    benefit_columns: tuple[str, ...] = DEFAULT_BENEFIT_COLUMNS,
    cost_columns: tuple[str, ...] = DEFAULT_COST_COLUMNS,
    weights: dict[str, float] | None = None,
    group_col: str = "university_id",
    score_col: str | None = None,
) -> pd.DataFrame:
    """Return one row per value of ``group_col`` with a TOPSIS ranking.

    The input is aggregated by ``group_col`` using the mean of each domain
    column. If ``score_col`` is supplied and present, that column's mean is
    also aggregated and included in the output.

    Returns
    -------
    DataFrame with columns:

    - ``group_col`` (default ``"university_id"``)
    - one column per used domain feature (mean across the group)
    - ``topsis_distance_pos``
    - ``topsis_distance_neg``
    - ``topsis_closeness`` (in [0, 1]; higher is better)
    - ``topsis_rank`` (1 = best)
    """
    used = list(benefit_columns) + list(cost_columns)
    _validate_inputs(
        df,
        benefit_columns=benefit_columns,
        cost_columns=cost_columns,
        weights=weights,
    )
    if group_col not in df.columns:
        raise KeyError(f"group_col '{group_col}' not in df.")

    normalized_weights = _resolve_weights(
        benefit_columns=benefit_columns, cost_columns=cost_columns, weights=weights
    )

    agg_cols = {c: "mean" for c in used}
    if score_col is not None and score_col in df.columns:
        agg_cols[score_col] = "mean"
    grouped = df.groupby(group_col, sort=True).agg(agg_cols).reset_index()

    X = grouped[used].astype(float).to_numpy()
    # Vector normalization: x_ij / sqrt(sum_i x_ij^2).
    denom = np.sqrt((X ** 2).sum(axis=0))
    # Guard zero-variance columns: if all values are zero, denom is 0.
    safe_denom = np.where(denom > 0, denom, 1.0)
    R = X / safe_denom

    w = np.array([normalized_weights[c] for c in used])
    V = R * w

    # Determine ideal best/worst positions.
    benefit_idx = [used.index(c) for c in benefit_columns]
    cost_idx = [used.index(c) for c in cost_columns]

    ideal_best = np.zeros(len(used))
    ideal_worst = np.zeros(len(used))
    for j in range(len(used)):
        col = V[:, j]
        if j in benefit_idx:
            ideal_best[j] = col.max()
            ideal_worst[j] = col.min()
        else:  # cost
            ideal_best[j] = col.min()
            ideal_worst[j] = col.max()

    d_pos = np.sqrt(((V - ideal_best) ** 2).sum(axis=1))
    d_neg = np.sqrt(((V - ideal_worst) ** 2).sum(axis=1))

    denominator = d_pos + d_neg
    closeness = np.where(denominator > 0, d_neg / denominator, 0.5)

    out = grouped.copy()
    out["topsis_distance_pos"] = d_pos
    out["topsis_distance_neg"] = d_neg
    out["topsis_closeness"] = closeness
    # Rank: 1 = best (highest closeness). Ties broken by group order for
    # reproducibility.
    order = np.argsort(-closeness, kind="stable")
    ranks = np.empty_like(order)
    ranks[order] = np.arange(1, len(order) + 1)
    out["topsis_rank"] = ranks

    return out.sort_values("topsis_rank").reset_index(drop=True)