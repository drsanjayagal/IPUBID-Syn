"""Explainability layer for IPUBID-Syn.

Public API
----------
- :mod:`src.explainability.shap_analysis` — SHAP global and local explanations
  (TreeExplainer and LinearExplainer only; KernelSHAP is rejected).
- :mod:`src.explainability.permutation_importance` — permutation importance
  with fold aggregation.
- :mod:`src.explainability.partial_dependence` — PDP and ICE.
- :mod:`src.explainability.explanation_report` — aggregated tables and
  Markdown reports.

Downstream, :mod:`src.experiments.experiment_06_explainability` wires these
into E6. Nothing in this package imports :mod:`src.experiments` or
:mod:`src.visualization`; results are returned as DataFrames and the
experiment layer is responsible for persistence.
"""

from __future__ import annotations

from .shap_analysis import (
    ShapUnavailableError,
    compute_shap_values,
    global_summary,
    local_explanation,
)

__all__ = [
    "ShapUnavailableError",
    "compute_shap_values",
    "global_summary",
    "local_explanation",
]

try:
    from .permutation_importance import permutation_importance_table
    __all__ += ["permutation_importance_table"]
except ImportError:  # pragma: no cover — module not yet generated
    pass

try:
    from .partial_dependence import (
        compute_partial_dependence,
        compute_ice,
    )
    __all__ += ["compute_partial_dependence", "compute_ice"]
except ImportError:  # pragma: no cover — module not yet generated
    pass

try:
    from .explanation_report import (
        ExplanationReport,
        build_explanation_report,
    )
    __all__ += ["ExplanationReport", "build_explanation_report"]
except ImportError:  # pragma: no cover — module not yet generated
    pass