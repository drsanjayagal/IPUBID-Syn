"""Feature engineering for IPUBID-Syn.

This package is the *only* sanctioned way to obtain a feature matrix from a
dataset. Downstream code (experiments, notebooks) must call
:func:`src.feature_engineering.build_feature_matrix` rather than selecting
columns directly. This enforces:

- Role-based feature selection from the schema.
- Target-aware exclusion of post-outcome columns.
- Leakage detection on every fit.
- Split-safe preprocessing pipelines that fit only on training data.

Modules
-------
- :mod:`src.feature_engineering.preprocessing`
- :mod:`src.feature_engineering.feature_builder`
- :mod:`src.feature_engineering.feature_selection`
- :mod:`src.feature_engineering.leakage_detection`
"""

from __future__ import annotations

from .preprocessing import (
    build_categorical_pipeline,
    build_numeric_pipeline,
    build_preprocessing_pipeline,
    cast_for_sklearn,
    split_columns_by_type,
)
from .feature_builder import FeatureMatrix, build_feature_matrix
from .feature_selection import (
    model_based_selection,
    univariate_selection,
    variance_filter,
)
from .leakage_detection import (
    LeakageError,
    LeakageReport,
    assert_no_leakage,
    detect_leakage,
)

__all__ = [
    # preprocessing
    "cast_for_sklearn",
    "split_columns_by_type",
    "build_numeric_pipeline",
    "build_categorical_pipeline",
    "build_preprocessing_pipeline",
    # feature builder
    "FeatureMatrix",
    "build_feature_matrix",
    # feature selection
    "variance_filter",
    "univariate_selection",
    "model_based_selection",
    # leakage
    "LeakageError",
    "LeakageReport",
    "detect_leakage",
    "assert_no_leakage",
]