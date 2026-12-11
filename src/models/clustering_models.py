"""Clustering model factories.

Callers use ``fit_predict`` for DBSCAN and either ``fit_predict`` or
``fit(...).labels_`` for KMeans and Agglomerative. DBSCAN has no
``predict`` method for unseen data; downstream code that needs predictions
on new data must re-fit or approximate via nearest centroid from the
labels — this is documented in E9's methodology section.
"""

from __future__ import annotations

import inspect
from typing import Any, Callable

from sklearn.base import BaseEstimator
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans

from .classification_models import ModelUnavailableError

__all__ = [
    "build_clustering_model",
    "available_clustering_models",
    "list_clustering_models",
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


def _build_kmeans(params: dict, random_state: int | None) -> BaseEstimator:
    return _build(KMeans, params, random_state)


def _build_dbscan(params: dict, random_state: int | None) -> BaseEstimator:
    return _build(DBSCAN, params, random_state)


def _build_agglomerative(params: dict, random_state: int | None) -> BaseEstimator:
    return _build(AgglomerativeClustering, params, random_state)


_BUILDERS: dict[str, Callable[[dict, int | None], BaseEstimator]] = {
    "kmeans": _build_kmeans,
    "dbscan": _build_dbscan,
    "agglomerative": _build_agglomerative,
}


def list_clustering_models() -> list[str]:
    return sorted(_BUILDERS)


def available_clustering_models(config: dict[str, Any]) -> list[str]:
    cl_cfg = config.get("clustering", {})
    return [
        name for name in _BUILDERS
        if cl_cfg.get(name, {}).get("enabled", False)
    ]


def build_clustering_model(
    name: str,
    config: dict[str, Any],
    *,
    random_state: int | None = None,
) -> BaseEstimator:
    if name not in _BUILDERS:
        raise KeyError(
            f"Unknown clustering model '{name}'. Known: {sorted(_BUILDERS)}."
        )
    cl_cfg = config.get("clustering", {}).get(name, {})
    params = dict(cl_cfg.get("params") or {})
    return _BUILDERS[name](params, random_state)