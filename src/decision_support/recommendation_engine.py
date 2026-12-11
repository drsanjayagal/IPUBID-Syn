"""Per-university recommendation table.

This is the join point between the canonical recommendation rule (defined in
:mod:`src.data_generation.decision_generator`, re-exported via
:mod:`src.decision_support.decision_engine`) and the multi-criteria ranking
in :mod:`src.decision_support.multicriteria_analysis`.

The output is the table E7 writes to
``results/tables/E7_recommendations.csv`` and, after formatting, to the
manuscript's decision-support comparison table.
"""

from __future__ import annotations

import pandas as pd

from .decision_engine import (
    _DECISION_TO_RULE,
    aggregate_by_university,
    apply_recommendation_rule,
)

__all__ = ["recommend_per_university"]


def recommend_per_university(
    df: pd.DataFrame,
    *,
    topsis_df: pd.DataFrame | None = None,
    skip_rule_if_present: bool = False,
) -> pd.DataFrame:
    """Return one row per university with recommendation, rationale, and rank.

    Parameters
    ----------
    df:
        Decision-support DataFrame at (university, period) grain. Must contain
        the eight domain features and ``institutional_performance_score``.
        If ``skip_rule_if_present`` is False and the input already has a
        ``recommended_decision`` column, the rule is re-run and verified
        (lock-step with the generator); if ``skip_rule_if_present`` is True,
        the input's ``recommended_decision`` column is trusted.
    topsis_df:
        Optional output of
        :func:`src.decision_support.multicriteria_analysis.topsis_rank`.
        Must contain ``university_id`` and ``topsis_rank``. If supplied, both
        ``topsis_rank`` and ``topsis_closeness`` are joined on
        ``university_id``.
    skip_rule_if_present:
        Skip the rule application if the input already has a
        ``recommended_decision`` column. See above.

    Returns
    -------
    DataFrame sorted by ``topsis_rank`` ascending if ``topsis_df`` is
    supplied, otherwise by ``university_id``. Columns:

    - ``university_id``
    - ``n_periods``
    - ``mean_performance_score``
    - ``std_performance_score``
    - ``dominant_decision``
    - ``rationale`` — the rule string that produced the dominant decision
    - ``n_distinct_decisions``
    - ``topsis_rank``, ``topsis_closeness`` — only if ``topsis_df`` supplied
    """
    if skip_rule_if_present and "recommended_decision" in df.columns:
        scored = df.copy()
    else:
        scored = apply_recommendation_rule(df)

    aggregated = aggregate_by_university(scored)

    # Rationale derived from the dominant decision via the shared rule table.
    aggregated["rationale"] = aggregated["dominant_decision"].map(
        lambda d: _DECISION_TO_RULE.get(str(d), "")
    )

    if topsis_df is not None:
        if "university_id" not in topsis_df.columns or "topsis_rank" not in topsis_df.columns:
            raise KeyError(
                "topsis_df must contain 'university_id' and 'topsis_rank'."
            )
        join_cols = ["university_id", "topsis_rank"]
        if "topsis_closeness" in topsis_df.columns:
            join_cols.append("topsis_closeness")
        aggregated = aggregated.merge(
            topsis_df[join_cols], on="university_id", how="left"
        )
        aggregated = aggregated.sort_values(
            "topsis_rank", kind="stable", na_position="last"
        ).reset_index(drop=True)
    else:
        aggregated = aggregated.sort_values(
            "university_id", kind="stable"
        ).reset_index(drop=True)

    return aggregated