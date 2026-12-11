"""General evaluation metrics for IPUBID-Syn.

This package provides task-generic evaluators used by all experiments
(E1, E2, E4, E5, E7, and the robustness/ablation experiments E8/E9). It is
deliberately separate from :mod:`src.defi.defi_evaluation`, which is
E5-specific; the two are independent on purpose so that a change to one
cannot silently affect the other. Both use :mod:`sklearn.metrics` as the
source of truth, so their metric definitions match.

Public API
----------
- :mod:`src.evaluation.classification_metrics`
- :mod:`src.evaluation.regression_metrics`
- :mod:`src.evaluation.anomaly_metrics`
- :mod:`src.evaluation.clustering_metrics`
- :mod:`src.evaluation.model_comparison`
"""

from __future__ import annotations

from .classification_metrics import (
    calibration_curve_table,
    classification_metrics,
    confusion_matrix_frame,
)
from .regression_metrics import regression_metrics
from .anomaly_metrics import (
    anomaly_metrics_at_threshold,
    precision_at_k,
    recall_at_k,
)
from .clustering_metrics import clustering_metrics, stability_score
from .model_comparison import (
    attach_confidence_intervals,
    build_comparison_table,
    rank_models,
)

__all__ = [
    # classification
    "classification_metrics",
    "confusion_matrix_frame",
    "calibration_curve_table",
    # regression
    "regression_metrics",
    # anomaly
    "precision_at_k",
    "recall_at_k",
    "anomaly_metrics_at_threshold",
    # clustering
    "clustering_metrics",
    "stability_score",
    # comparison
    "build_comparison_table",
    "rank_models",
    "attach_confidence_intervals",
]