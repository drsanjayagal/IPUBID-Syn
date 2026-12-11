"""Decision support for IPUBID-Syn.

Public API
----------
- :mod:`src.decision_support.decision_engine` — applies the canonical
  recommendation rule and adds per-row provenance and per-university
  aggregation. Reuses :func:`src.data_generation.decision_generator.recommend`
  so the rule is defined in exactly one place.
- :mod:`src.decision_support.multicriteria_analysis` — weighted scoring and
  TOPSIS over the eight domain-feature columns of
  ``institutional_decisions``.
- :mod:`src.decision_support.optimization` — budget and resource allocation
  optimization under linear constraints.
- :mod:`src.decision_support.recommendation_engine` — per-university
  recommendations with structured rationale strings.

Nothing in this package imports :mod:`src.experiments` or
:mod:`src.visualization`. Results are DataFrames and the experiment layer is
responsible for persistence.
"""

from __future__ import annotations

from .decision_engine import (
    DecisionError,
    aggregate_by_university,
    apply_recommendation_rule,
    decision_distribution,
)
from .multicriteria_analysis import (
    DEFAULT_BENEFIT_COLUMNS,
    DEFAULT_COST_COLUMNS,
    DOMAIN_COLUMNS,
    weighted_score,
    topsis_rank,
)

__all__ = [
    # decision engine
    "DecisionError",
    "apply_recommendation_rule",
    "aggregate_by_university",
    "decision_distribution",
    # MCDA
    "DOMAIN_COLUMNS",
    "DEFAULT_BENEFIT_COLUMNS",
    "DEFAULT_COST_COLUMNS",
    "weighted_score",
    "topsis_rank",
]

try:
    from .optimization import allocate_budget
    __all__ += ["allocate_budget"]
except ImportError:  # pragma: no cover
    pass

try:
    from .recommendation_engine import recommend_per_university
    __all__ += ["recommend_per_university"]
except ImportError:  # pragma: no cover
    pass