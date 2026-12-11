"""Voting and stacking ensembles.

Base estimator selection
------------------------
``model_config.yaml`` does not specify base estimators for these ensembles.
The default base set (documented here so experiment reports can cite it):

- Classification: ``["logistic_regression", "random_forest", "gradient_boosting"]``
- Regression: ``["linear_regression", "random_forest_regressor",
  "gradient_boosting_regressor"]``

All three members of each default set are always available in sklearn. The
caller can override the base set via the optional ``base_estimators``
argument, which is what E7 uses for its ablation comparisons.

Meta-learners
-------------
- Stacking classifier: ``LogisticRegression(max_iter=1000)``
- Stacking regressor: ``Ridge(alpha=1.0)``

These are the standard choices and are not overridden by config because they
are part of the ensemble's interface, not a tunable hyperparameter.
"""

from __future__ import annotations

from typing import Any, Sequence

from sklearn.base import BaseEstimator
from sklearn.ensemble import StackingClassifier, StackingRegressor, VotingClassifier, VotingRegressor
from sklearn.linear_model import LogisticRegression, Ridge

from .classification_models import (
    ModelUnavailableError,
    build_classifier,
)
from .regression_models import build_regressor

__all__ = [
    "build_ensemble",
    "available_ensembles",
    "list_ensembles",
    "DEFAULT_CLASSIFIER_BASE",
    "DEFAULT_REGRESSOR_BASE",
]

DEFAULT_CLASSIFIER_BASE: tuple[str, ...] = (
    "logistic_regression",
    "random_forest",
    "gradient_boosting",
)
DEFAULT_REGRESSOR_BASE: tuple[str, ...] = (
    "linear_regression",
    "random_forest_regressor",
    "gradient_boosting_regressor",
)


def _resolve_base(
    names: Sequence[str],
    kind: str,
    config: dict[str, Any],
    random_state: int | None,
) -> list[tuple[str, BaseEstimator]]:
    """Return ``[(name, estimator), ...]`` for ``names``."""
    pairs: list[tuple[str, BaseEstimator]] = []
    for name in names:
        if kind == "classifier":
            est = build_classifier(name, config, random_state=random_state)
        elif kind == "regressor":
            est = build_regressor(name, config, random_state=random_state)
        else:
            raise ValueError(f"kind must be 'classifier' or 'regressor', got {kind!r}.")
        pairs.append((name, est))
    return pairs


def _build_voting_classifier(
    params: dict,
    config: dict[str, Any],
    random_state: int | None,
    base_estimators: Sequence[str] | None,
) -> BaseEstimator:
    names = tuple(base_estimators) if base_estimators else DEFAULT_CLASSIFIER_BASE
    bases = _resolve_base(names, "classifier", config, random_state)
    return VotingClassifier(estimators=bases, **params)


def _build_stacking_classifier(
    params: dict,
    config: dict[str, Any],
    random_state: int | None,
    base_estimators: Sequence[str] | None,
) -> BaseEstimator:
    names = tuple(base_estimators) if base_estimators else DEFAULT_CLASSIFIER_BASE
    bases = _resolve_base(names, "classifier", config, random_state)
    return StackingClassifier(
        estimators=bases,
        final_estimator=LogisticRegression(max_iter=1000, random_state=random_state),
        **params,
    )


def _build_voting_regressor(
    params: dict,
    config: dict[str, Any],
    random_state: int | None,
    base_estimators: Sequence[str] | None,
) -> BaseEstimator:
    names = tuple(base_estimators) if base_estimators else DEFAULT_REGRESSOR_BASE
    bases = _resolve_base(names, "regressor", config, random_state)
    return VotingRegressor(estimators=bases, **params)


def _build_stacking_regressor(
    params: dict,
    config: dict[str, Any],
    random_state: int | None,
    base_estimators: Sequence[str] | None,
) -> BaseEstimator:
    names = tuple(base_estimators) if base_estimators else DEFAULT_REGRESSOR_BASE
    bases = _resolve_base(names, "regressor", config, random_state)
    return StackingRegressor(
        estimators=bases,
        final_estimator=Ridge(alpha=1.0, random_state=random_state),
        **params,
    )


# name -> (builder, default params to override when config lacks them)
_BUILDERS = {
    "voting_classifier": _build_voting_classifier,
    "stacking_classifier": _build_stacking_classifier,
    "voting_regressor": _build_voting_regressor,
    "stacking_regressor": _build_stacking_regressor,
}


def list_ensembles() -> list[str]:
    return sorted(_BUILDERS)


def available_ensembles(config: dict[str, Any]) -> list[str]:
    """Return ensemble names enabled in ``config['ensembles']``.

    The ``ensembles`` block in ``model_config.yaml`` uses ``voting`` and
    ``stacking`` as keys. This function maps those to the module's specific
    classifier/regressor names so that a single ``enabled: true`` toggle
    makes all four variants available. If a caller wants only the classifier
    variants, they should pass ``base_estimators`` explicitly to
    :func:`build_ensemble`.
    """
    ens_cfg = config.get("ensembles", {})
    names: list[str] = []
    if ens_cfg.get("voting", {}).get("enabled", False):
        names.extend(["voting_classifier", "voting_regressor"])
    if ens_cfg.get("stacking", {}).get("enabled", False):
        names.extend(["stacking_classifier", "stacking_regressor"])
    return names


def build_ensemble(
    name: str,
    config: dict[str, Any],
    *,
    random_state: int | None = None,
    base_estimators: Sequence[str] | None = None,
) -> BaseEstimator:
    """Return an unfitted ensemble for ``name``.

    Parameters
    ----------
    name:
        One of ``voting_classifier``, ``stacking_classifier``,
        ``voting_regressor``, ``stacking_regressor``.
    config:
        Full ``model_config.yaml`` contents.
    random_state:
        Seed for base estimators and the meta-learner.
    base_estimators:
        Override the default base set. Must be valid names for the
        corresponding factory (``build_classifier`` or ``build_regressor``).
    """
    if name not in _BUILDERS:
        raise KeyError(
            f"Unknown ensemble '{name}'. Known: {sorted(_BUILDERS)}."
        )

    if name.endswith("_classifier"):
        default_params: dict[str, Any] = {"voting": "soft"} if name == "voting_classifier" else {
            "cv": 5, "stack_method": "predict_proba"
        }
        ens_key = "voting" if name.startswith("voting") else "stacking"
    else:
        default_params = {} if name == "voting_regressor" else {"cv": 5}
        ens_key = "voting" if name.startswith("voting") else "stacking"

    cfg_block = config.get("ensembles", {}).get(ens_key, {}).get("params") or {}
    params = {**default_params, **dict(cfg_block)}

    return _BUILDERS[name](params, config, random_state, base_estimators)