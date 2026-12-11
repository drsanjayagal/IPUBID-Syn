"""Anomaly detection model factories.

Note on LOF
-----------
:class:`sklearn.neighbors.LocalOutlierFactor` defaults to ``novelty=False``,
which supports only ``fit_predict`` on the training data. This module sets
``novelty=True`` explicitly so that ``decision_function`` works on held-out
data — which is the pattern E3 uses. Config values for the LOF are still
passed through.

Note on contamination
---------------------
``contamination`` from ``model_config.yaml`` is passed to the estimator. The
score-to-label threshold is derived by :mod:`src.defi.anomaly_analysis` from
the estimator's ``contamination`` attribute when present.
"""

from __future__ import annotations

import inspect
from typing import Any, Callable

from sklearn.base import BaseEstimator
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM

from .classification_models import ModelUnavailableError

__all__ = [
    "build_anomaly_model",
    "available_anomaly_models",
    "list_anomaly_models",
]


def _sanitize_params(estimator_class: Callable, params: dict[str, Any]) -> dict[str, Any]:
    try:
        sig = inspect.signature(estimator_class.__init__)
    except (ValueError, TypeError):
        return dict(params)
    has_var_kw = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )
    if has_var_kw:
        return dict(params)
    valid_keys = set(sig.parameters.keys()) - {"self"}
    return {k: v for k, v in params.items() if k in valid_keys}


def _accepted_params(estimator_class: Callable) -> set[str]:
    try:
        sig = inspect.signature(estimator_class.__init__)
    except (ValueError, TypeError):
        return set()
    return set(sig.parameters.keys()) - {"self"}


def _build(
    estimator_class: Callable,
    params: dict[str, Any],
    random_state: int | None,
) -> BaseEstimator:
    cleaned = _sanitize_params(estimator_class, params)
    if (
        random_state is not None
        and "random_state" not in cleaned
        and "random_state" in _accepted_params(estimator_class)
    ):
        cleaned["random_state"] = int(random_state)
    return estimator_class(**cleaned)


def _build_isolation_forest(params: dict, random_state: int | None) -> BaseEstimator:
    return _build(IsolationForest, params, random_state)


def _build_local_outlier_factor(params: dict, random_state: int | None) -> BaseEstimator:
    # Force novelty=True so that decision_function works on held-out data.
    cleaned = dict(params)
    cleaned["novelty"] = True
    return _build(LocalOutlierFactor, cleaned, random_state)


def _build_one_class_svm(params: dict, random_state: int | None) -> BaseEstimator:
    return _build(OneClassSVM, params, random_state)


_BUILDERS: dict[str, Callable[[dict, int | None], BaseEstimator]] = {
    "isolation_forest": _build_isolation_forest,
    "local_outlier_factor": _build_local_outlier_factor,
    "one_class_svm": _build_one_class_svm,
}


def list_anomaly_models() -> list[str]:
    return sorted(_BUILDERS)


def available_anomaly_models(config: dict[str, Any]) -> list[str]:
    anom_cfg = config.get("anomaly", {})
    return [
        name for name in _BUILDERS
        if anom_cfg.get(name, {}).get("enabled", False)
    ]


def build_anomaly_model(
    name: str,
    config: dict[str, Any],
    *,
    random_state: int | None = None,
) -> BaseEstimator:
    """Return an unfitted anomaly detector for ``name``.

    The estimator exposes ``fit(X)`` and ``decision_function(X)``.
    ``contamination`` from config is passed through and, if present on the
    estimator as an attribute, is used by
    :func:`src.defi.anomaly_analysis.anomaly_scores_and_labels` to derive
    the anomaly threshold.
    """
    if name not in _BUILDERS:
        raise KeyError(
            f"Unknown anomaly model '{name}'. Known: {sorted(_BUILDERS)}."
        )
    anom_cfg = config.get("anomaly", {}).get(name, {})
    params = dict(anom_cfg.get("params") or {})
    return _BUILDERS[name](params, random_state)