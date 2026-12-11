"""Model factories and persistence for IPUBID-Syn.

Public API
----------
- Classification: :func:`build_classifier`, :func:`available_classifiers`,
  :func:`list_classifiers`
- Regression: :func:`build_regressor`, :func:`available_regressors`,
  :func:`list_regressors`
- Anomaly: :func:`build_anomaly_model`, :func:`available_anomaly_models`,
  :func:`list_anomaly_models`
- Clustering: :func:`build_clustering_model`, :func:`available_clustering_models`,
  :func:`list_clustering_models`
- Ensembles: :func:`build_ensemble`, :func:`available_ensembles`,
  :func:`list_ensembles`
- Persistence: :func:`save_model`, :func:`load_model`
- Error: :class:`ModelUnavailableError`

All factories return **unfitted** sklearn-compatible estimators and require
``random_state`` to be passed by the caller. The project-wide seeding rule
is: the caller derives a seed from :func:`src.utils.seed_utils.rng_for` and
passes it here; the factory never generates a seed itself.

Optional models
---------------
``build_graph_model`` and ``build_temporal_model`` are exported only when
``src.models.graph_models`` and ``src.models.temporal_models`` are importable.
They are optional throughout the project and are never required for core
pipeline execution.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib

from .classification_models import (
    ModelUnavailableError,
    available_classifiers,
    build_classifier,
    list_classifiers,
)
from .regression_models import (
    available_regressors,
    build_regressor,
    list_regressors,
)
from .anomaly_models import (
    available_anomaly_models,
    build_anomaly_model,
    list_anomaly_models,
)
from .clustering_models import (
    available_clustering_models,
    build_clustering_model,
    list_clustering_models,
)
from .ensemble_models import (
    available_ensembles,
    build_ensemble,
    list_ensembles,
)

__all__ = [
    # exception
    "ModelUnavailableError",
    # classification
    "build_classifier",
    "available_classifiers",
    "list_classifiers",
    # regression
    "build_regressor",
    "available_regressors",
    "list_regressors",
    # anomaly
    "build_anomaly_model",
    "available_anomaly_models",
    "list_anomaly_models",
    # clustering
    "build_clustering_model",
    "available_clustering_models",
    "list_clustering_models",
    # ensembles
    "build_ensemble",
    "available_ensembles",
    "list_ensembles",
    # persistence
    "save_model",
    "load_model",
]

# Conditionally export optional builders.
try:
    from .graph_models import available_graph_models, build_graph_model
    __all__ += ["build_graph_model", "available_graph_models"]
except ImportError:
    pass

try:
    from .temporal_models import available_temporal_models, build_temporal_model
    __all__ += ["build_temporal_model", "available_temporal_models"]
except ImportError:
    pass


def save_model(estimator: Any, path: str | Path) -> Path:
    """Persist ``estimator`` via joblib and return the resolved path.

    The parent directory is created if missing. joblib is used for
    scikit-learn-compatible estimators; non-joblib-friendly objects will
    raise a TypeError here, which is the intended failure mode.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(estimator, target)
    return target


def load_model(path: str | Path) -> Any:
    """Load a joblib-persisted estimator and return it."""
    return joblib.load(Path(path))