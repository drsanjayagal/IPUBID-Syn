"""Classification model factories.

Public functions
----------------
:func:`list_classifiers`      names of every classifier the module can build
:func:`available_classifiers` names of classifiers that are both enabled in
                              the config and constructible on this machine
:func:`build_classifier`      return an unfitted estimator for ``name``

Random state
------------
Every builder injects ``random_state`` if the estimator accepts one and the
config has not already set it. The caller supplies the seed; the factory
never derives one itself.
"""

from __future__ import annotations

import inspect
from typing import Any, Callable

from sklearn.base import BaseEstimator
from sklearn.ensemble import (
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

try:
    from xgboost import XGBClassifier  # type: ignore
    _HAS_XGB: bool = True
except ImportError:  # pragma: no cover
    XGBClassifier = None  # type: ignore
    _HAS_XGB = False

try:
    from lightgbm import LGBMClassifier  # type: ignore
    _HAS_LGBM: bool = True
except ImportError:  # pragma: no cover
    LGBMClassifier = None  # type: ignore
    _HAS_LGBM = False

__all__ = [
    "ModelUnavailableError",
    "build_classifier",
    "available_classifiers",
    "list_classifiers",
]


class ModelUnavailableError(RuntimeError):
    """Raised when a requested model cannot be built on this machine."""


# ---------------------------------------------------------------------------
# Builders (name -> callable returning an unfitted estimator).
# ---------------------------------------------------------------------------

def _sanitize_params(estimator_class: Callable, params: dict[str, Any]) -> dict[str, Any]:
    """Drop any keys the estimator's ``__init__`` does not accept.

    If the estimator's ``__init__`` accepts ``**kwargs``, no key is dropped.
    """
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


def _accepted_params(estimator_class: Callable) -> set[str]:
    try:
        sig = inspect.signature(estimator_class.__init__)
    except (ValueError, TypeError):
        return set()
    return set(sig.parameters.keys()) - {"self"}


def _build_logistic_regression(params: dict, random_state: int | None) -> BaseEstimator:
    return _build(LogisticRegression, params, random_state)


def _build_decision_tree(params: dict, random_state: int | None) -> BaseEstimator:
    return _build(DecisionTreeClassifier, params, random_state)


def _build_random_forest(params: dict, random_state: int | None) -> BaseEstimator:
    return _build(RandomForestClassifier, params, random_state)


def _build_gradient_boosting(params: dict, random_state: int | None) -> BaseEstimator:
    return _build(GradientBoostingClassifier, params, random_state)


def _build_xgboost(params: dict, random_state: int | None) -> BaseEstimator:
    if not _HAS_XGB:
        raise ModelUnavailableError(
            "xgboost is not installed. Install it with `pip install xgboost`, "
            "or set `classification.xgboost.enabled: false` in model_config.yaml."
        )
    return _build(XGBClassifier, params, random_state)


def _build_lightgbm(params: dict, random_state: int | None) -> BaseEstimator:
    if not _HAS_LGBM:
        raise ModelUnavailableError(
            "lightgbm is not installed. Install it with `pip install lightgbm`, "
            "or set `classification.lightgbm.enabled: false` in model_config.yaml."
        )
    return _build(LGBMClassifier, params, random_state)


def _build_svm(params: dict, random_state: int | None) -> BaseEstimator:
    return _build(SVC, params, random_state)


_BUILDERS: dict[str, Callable[[dict, int | None], BaseEstimator]] = {
    "logistic_regression": _build_logistic_regression,
    "decision_tree": _build_decision_tree,
    "random_forest": _build_random_forest,
    "gradient_boosting": _build_gradient_boosting,
    "xgboost": _build_xgboost,
    "lightgbm": _build_lightgbm,
    "svm": _build_svm,
}


# ---------------------------------------------------------------------------
# Public API.
# ---------------------------------------------------------------------------

def list_classifiers() -> list[str]:
    """Return the names of every classifier this module can build."""
    return sorted(_BUILDERS)


def available_classifiers(
    config: dict[str, Any],
    *,
    only_buildable: bool = True,
) -> list[str]:
    """Return names that are enabled in ``config['classification']``.

    Parameters
    ----------
    config:
        Full ``model_config.yaml`` contents.
    only_buildable:
        If True (default), exclude ``xgboost`` and ``lightgbm`` when the
        corresponding package is not installed, so that the returned list
        can be iterated without :class:`ModelUnavailableError`.
    """
    cls_cfg = config.get("classification", {})
    names: list[str] = []
    for name in _BUILDERS:
        entry = cls_cfg.get(name, {})
        if not entry.get("enabled", False):
            continue
        if only_buildable:
            if name == "xgboost" and not _HAS_XGB:
                continue
            if name == "lightgbm" and not _HAS_LGBM:
                continue
        names.append(name)
    return names


def build_classifier(
    name: str,
    config: dict[str, Any],
    *,
    random_state: int | None = None,
) -> BaseEstimator:
    """Return an unfitted classifier for ``name``.

    Raises
    ------
    KeyError
        If ``name`` is not a recognised classifier.
    ModelUnavailableError
        If the requested classifier requires a package that is not installed.
    """
    if name not in _BUILDERS:
        raise KeyError(
            f"Unknown classifier '{name}'. "
            f"Known: {sorted(_BUILDERS)}."
        )
    cls_cfg = config.get("classification", {}).get(name, {})
    params = dict(cls_cfg.get("params") or {})
    return _BUILDERS[name](params, random_state)