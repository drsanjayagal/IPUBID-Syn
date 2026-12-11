"""Tokenomics analytics for IPUBID-Syn.

Every function in this package:

- accepts either a ``pandas.DataFrame`` or a path to a CSV file,
- returns either a ``DataFrame`` or a ``dict[str, DataFrame]``,
- is deterministic given its input,
- does not plot or write files.

The reconciliation identity in :mod:`src.tokenomics.token_engine` is the
determinism contract between the token generator (FILE 035) and this layer.
"""

from __future__ import annotations

from .token_engine import (
    ReconciliationReport,
    circulation_series,
    per_student_balances,
    reconcile,
    token_type_totals,
)
from .reward_engine import (
    effectiveness_by_study_year,
    effectiveness_by_type,
    reward_to_participation_ratio,
)
from .loyalty_analytics import (
    cohort_retention_association,
    participation_by_university,
    retention_by_participation_quartile,
)
from .token_evaluation import (
    adoption_rate,
    concentration_metrics,
    circulation_velocity,
    full_evaluation,
)

__all__ = [
    "ReconciliationReport",
    "reconcile",
    "token_type_totals",
    "circulation_series",
    "per_student_balances",
    "effectiveness_by_study_year",
    "effectiveness_by_type",
    "reward_to_participation_ratio",
    "participation_by_university",
    "cohort_retention_association",
    "retention_by_participation_quartile",
    "adoption_rate",
    "circulation_velocity",
    "concentration_metrics",
    "full_evaluation",
]