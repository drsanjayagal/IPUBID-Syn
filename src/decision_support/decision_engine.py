"""Decision engine: applies the canonical recommendation rule.

The rule itself is defined once, in
:func:`src.data_generation.decision_generator.recommend`. This module
**imports** that function rather than re-implementing it. If the rule ever
changes, it changes in one place and both the generator and the runtime
engine produce identical labels. This invariant is asserted in
``tests/test_data_generation.py`` (the generator) and in
``tests/test_pipeline.py`` (the runtime).

The engine adds three things on top of the raw rule:

1. Per-row provenance: which input feature drove the decision (the deciding
   condition, from a fixed lookup table).
2. Per-university aggregation: mean score, decision distribution, and the
   dominant decision.
3. A whole-dataset decision distribution, exhaustive over
   :data:`RECOMMENDED_DECISIONS`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..data_generation.decision_generator import recommend
from ..data_generation.schema import RECOMMENDED_DECISIONS

__all__ = [
    "DecisionError",
    "apply_recommendation_rule",
    "aggregate_by_university",
    "decision_distribution",
]


class DecisionError(ValueError):
    """Raised when required decision-support columns are missing."""


_REQUIRED_COLUMNS: tuple[str, ...] = (
    "university_id",
    "period",
    "marketing_efficiency",
    "engagement_index",
    "blockchain_trust_score",
    "token_adoption_rate",
    "financial_risk_score",
    "fraud_probability",
    "admission_conversion_probability",
    "retention_probability",
    "institutional_performance_score",
)


def _validate_columns(df: pd.DataFrame, columns: tuple[str, ...] = _REQUIRED_COLUMNS) -> None:
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise DecisionError(
            f"Decision-support data missing columns: {missing}. "
            f"Expected columns: {sorted(columns)}."
        )


# The rule's conditions, in evaluation order. The first condition that fires
# determines the decision. Documented here so per-row provenance can be
# attributed to a named rule. If the rule in
# :func:`recommend` ever changes, this mapping must change in lock-step, and
# the lock-step is what `tests/test_pipeline.py::test_decision_provenance_consistent`
# enforces.
_PROVENANCE_RULES: tuple[tuple[str, str], ...] = (
    ("fraud_probability > 0.60 or financial_risk_score > 0.70", "tighten_financial_risk_controls"),
    ("marketing_efficiency < 0.40 and admission_conversion_probability < 0.30", "increase_marketing_investment"),
    ("blockchain_trust_score < 0.50 or fraud_probability > 0.40", "optimize_blockchain_readiness"),
    ("token_adoption_rate < 0.30", "expand_token_loyalty_program"),
    ("engagement_index < 0.40 or retention_probability < 0.60", "review_retention_initiatives"),
    ("otherwise", "maintain_current_strategy"),
)

_DECISION_TO_RULE: dict[str, str] = {d: r for r, d in _PROVENANCE_RULES}


def apply_recommendation_rule(
    df: pd.DataFrame,
    *,
    verify_against_generator_column: bool = True,
) -> pd.DataFrame:
    """Return a copy of ``df`` with ``recommended_decision`` and ``provenance``.

    Parameters
    ----------
    df:
        Decision-support DataFrame. Must contain the eight domain features.
        May also contain a generator-produced ``recommended_decision`` column;
        if it does and ``verify_against_generator_column=True``, the two must
        agree for every row or a :class:`DecisionError` is raised.
    verify_against_generator_column:
        If True (default) and the input has a ``recommended_decision``
        column, assert that the engine's output equals it. This is the
        generator-engine lock-step invariant. If False, the input column is
        overwritten silently.

    Returns
    -------
    DataFrame with new columns ``recommended_decision`` and ``provenance``
    (the rule string that fired).
    """
    _validate_columns(df)

    out = df.copy()
    decisions: list[str] = []
    provenances: list[str] = []
    for _, row in out.iterrows():
        d = recommend(
            fraud_probability=float(row["fraud_probability"]),
            financial_risk_score=float(row["financial_risk_score"]),
            marketing_efficiency=float(row["marketing_efficiency"]),
            admission_conversion_probability=float(row["admission_conversion_probability"]),
            blockchain_trust_score=float(row["blockchain_trust_score"]),
            token_adoption_rate=float(row["token_adoption_rate"]),
            engagement_index=float(row["engagement_index"]),
            retention_probability=float(row["retention_probability"]),
        )
        decisions.append(d)
        provenances.append(_DECISION_TO_RULE[d])

    decisions_arr = np.array(decisions, dtype=object)
    unknown = set(decisions) - set(RECOMMENDED_DECISIONS)
    if unknown:
        raise DecisionError(
            f"Rule produced decisions outside the schema vocabulary: "
            f"{sorted(unknown)}. Schema allows: {sorted(RECOMMENDED_DECISIONS)}."
        )

    if verify_against_generator_column and "recommended_decision" in df.columns:
        mismatch = (df["recommended_decision"].astype(str).to_numpy() != decisions_arr)
        n_mismatch = int(np.sum(mismatch))
        if n_mismatch > 0:
            raise DecisionError(
                f"Engine output disagrees with generator's "
                f"recommended_decision on {n_mismatch} rows. The rule in "
                f"src.data_generation.decision_generator.recommend is not "
                f"being imported by the engine — a lock-step violation."
            )

    out["recommended_decision"] = decisions_arr
    out["provenance"] = provenances
    return out


def aggregate_by_university(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate decisions per university.

    Returns one row per university with columns:

    - ``university_id``
    - ``n_periods``
    - ``mean_performance_score``
    - ``std_performance_score``
    - ``dominant_decision`` (the most frequent decision across the
      university's periods; ties broken by frequency, then by the decision
      vocabulary's declaration order)
    - ``n_distinct_decisions`` (number of distinct decisions the university
      received across its periods)
    """
    _validate_columns(df)

    rows: list[dict] = []
    for uid, group in df.groupby("university_id", sort=True):
        scores = group["institutional_performance_score"].astype(float)
        decisions = group["recommended_decision"].astype(str)
        counts = decisions.value_counts()
        if not counts.empty:
            # Break ties by declaration order in RECOMMENDED_DECISIONS.
            max_count = int(counts.iloc[0])
            tied = [d for d, c in counts.items() if c == max_count]
            for candidate in RECOMMENDED_DECISIONS:
                if candidate in tied:
                    dominant = candidate
                    break
            else:
                dominant = str(counts.index[0])
        else:
            dominant = ""
        rows.append(
            {
                "university_id": uid,
                "n_periods": int(len(group)),
                "mean_performance_score": float(scores.mean()),
                "std_performance_score": float(scores.std(ddof=0)),
                "dominant_decision": dominant,
                "n_distinct_decisions": int(decisions.nunique()),
            }
        )
    return pd.DataFrame(rows).sort_values("university_id").reset_index(drop=True)


def decision_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """Return the distribution of ``recommended_decision`` across ``df``.

    Exhaustive over :data:`RECOMMENDED_DECISIONS`: every decision has a row
    even if its count is zero. Columns: ``decision``, ``count``, ``fraction``.
    """
    if "recommended_decision" not in df.columns:
        raise DecisionError(
            "'recommended_decision' column required; call "
            "apply_recommendation_rule first."
        )
    counts = df["recommended_decision"].astype(str).value_counts().to_dict()
    total = int(len(df))
    rows = []
    for decision in RECOMMENDED_DECISIONS:
        c = int(counts.get(decision, 0))
        rows.append(
            {
                "decision": decision,
                "count": c,
                "fraction": (c / total) if total else float("nan"),
            }
        )
    return pd.DataFrame(rows)