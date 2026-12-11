"""Regression model factories.

Same contract as :mod:`src.models.classification_models`: unfitted
estimators, caller-supplied ``random_state``, ``ModelUnavailableError`` for
missing optional packages.
"""

from __future__ import annotations

import inspect
from typing import Any, Callable

from sklearn.base import BaseEstimator
from sklearn.ensemble import (
    GradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression

try:
    from xgboost import XGBRegressor  # type: ignore
    _HAS_XGB: bool = True
except ImportError:  # pragma: no cover
    XGBRegressor = None  # type: ignore
    _HAS_XGB = False

from .classification_models import ModelUnavailableError

__all__ = [
    "build_regressor",
    "available_regressors",
    "list_regressors",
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


def _build_linear_regression(params: dict, random_state: int | None) -> BaseEstimator:
    return _build(LinearRegression, params, random_state)


def _build_random_forest(params: dict, random_state: int | None) -> BaseEstimator:
    return _build(RandomForestRegressor, params, random_state)


def _build_gradient_boosting(params: dict, random_state: int | None) -> BaseEstimator:
    return _build(GradientBoostingRegressor, params, random_state)


def _build_xgboost(params: dict, random_state: int | None) -> BaseEstimator:
    if not _HAS_XGB:
        raise ModelUnavailableError(
            "xgboost is not installed. Install it with `pip install xgboost`, "
            "or set `regression.xgboost_regressor.enabled: false` in model_config.yaml."
        )
    return _build(XGBRegressor, params, random_state)


_BUILDERS: dict[str, Callable[[dict, int | None], BaseEstimator]] = {
    "linear_regression": _build_linear_regression,
    "random_forest_regressor": _build_random_forest,
    "gradient_boosting_regressor": _build_gradient_boosting,
    "xgboost_regressor": _build_xgboost,
}


def list_regressors() -> list[str]:
    return sorted(_BUILDERS)


def available_regressors(
    config: dict[str, Any],
    *,
    only_buildable: bool = True,
) -> list[str]:
    reg_cfg = config.get("regression", {})
    names: list[str] = []
    for name in _BUILDERS:
        if not reg_cfg.get(name, {}).get("enabled", False):
            continue
        if only_buildable and name == "xgboost_regressor" and not _HAS_XGB:
            continue
        names.append(name)
    return names


def build_regressor(
    name: str,
    config: dict[str, Any],
    *,
    random_state: int | None = None,
) -> BaseEstimator:
    if name not in _BUILDERS:
        raise KeyError(
            f"Unknown regressor '{name}'. Known: {sorted(_BUILDERS)}."
        )
    reg_cfg = config.get("regression", {}).get(name, {})
    params = dict(reg_cfg.get("params") or {})
    return _BUILDERS[name](params, random_state)