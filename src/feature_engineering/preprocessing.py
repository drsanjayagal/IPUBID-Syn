"""Split-safe preprocessing pipelines.

The functions here **build** pipelines but do not fit them. The caller is
responsible for calling ``pipeline.fit(X_train)`` on training data only. This
is the only safe usage pattern for sklearn pipelines and the one every
experiment in this project uses.

Pandas nullable dtypes and version drift
----------------------------------------
The generated CSVs use pandas nullable dtypes (``Int64``, ``Float64``,
``boolean``, ``string``) to allow MCAR missingness. sklearn estimators do
not accept these dtypes directly. :func:`cast_for_sklearn` converts them to
``float64`` (for numeric and boolean) or ``object`` (for strings) while
preserving NaN. This cast must happen *before* the pipeline's ``fit`` call.

String columns may arrive with any of the following dtype names depending
on the pandas version:

- ``"object"`` — pandas ≤2.x default for string columns
- ``"string"`` — pandas extension dtype (``pd.StringDtype``)
- ``"str"``    — pandas 3.x default for string columns
- ``"category"`` — explicitly categorical columns

All four are treated as categorical. The dispatch uses
:func:`pandas.api.types.is_string_dtype` and ``is_object_dtype`` as the
primary checks so that future pandas changes are absorbed automatically.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

__all__ = [
    "cast_for_sklearn",
    "split_columns_by_type",
    "build_numeric_pipeline",
    "build_categorical_pipeline",
    "build_preprocessing_pipeline",
]

# Numeric dtype names. Kept as explicit sets so that nullable extension
# dtypes are recognised even if pd.api.types helpers change semantics.
_NULLABLE_INT_DTYPES = frozenset({"Int64", "Int32", "Int16", "Int8"})
_NULLABLE_FLOAT_DTYPES = frozenset({"Float64", "Float32"})
_BOOLEAN_DTYPES = frozenset({"boolean", "bool"})

# String-like dtype names. Includes ``"str"`` for pandas 3.x.
_STRING_DTYPES = frozenset({"string", "object", "category", "str"})


def _is_numeric_like(series: pd.Series) -> bool:
    """Return True if ``series`` belongs to the numeric family."""
    name = series.dtype.name
    return (
        pd.api.types.is_numeric_dtype(series)
        or pd.api.types.is_bool_dtype(series)
        or name in _NULLABLE_INT_DTYPES
        or name in _NULLABLE_FLOAT_DTYPES
        or name in _BOOLEAN_DTYPES
    )


def _is_categorical_like(series: pd.Series) -> bool:
    """Return True if ``series`` belongs to the string/categorical family."""
    name = series.dtype.name
    return (
        pd.api.types.is_string_dtype(series)
        or pd.api.types.is_object_dtype(series)
        or name in _STRING_DTYPES
    )


def cast_for_sklearn(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``df`` with sklearn-compatible dtypes.

    - ``Int64``/``Int32``/... → ``float64`` (preserves NaN).
    - ``Float64``/``Float32`` → ``float64``.
    - ``boolean`` → ``float64`` with True=1.0, False=0.0, NaN preserved.
    - ``string``/``str``/``category`` → ``object`` with missing preserved
      as ``pd.NA``.

    Non-recognised dtypes are left unchanged; the caller is responsible for
    handling them (typically by excluding the column at the feature-builder
    stage).
    """
    out = df.copy()
    for col in out.columns:
        dtype_name = out[col].dtype.name
        if dtype_name in _NULLABLE_INT_DTYPES or dtype_name in _NULLABLE_FLOAT_DTYPES:
            out[col] = out[col].astype("float64")
        elif dtype_name in _BOOLEAN_DTYPES:
            # Cast through Float64 first so pandas NA survives; then to float64.
            out[col] = out[col].astype("Float64").astype("float64")
        elif dtype_name in _STRING_DTYPES:
            out[col] = out[col].astype("object")
    return out


def split_columns_by_type(
    df: pd.DataFrame,
    columns: Sequence[str],
) -> tuple[list[str], list[str]]:
    """Return ``(numeric_columns, categorical_columns)`` for ``columns``.

    Numeric includes nullable integers, floats, and booleans.
    Categorical includes any string-like dtype: ``object``, ``string``,
    ``str``, and ``category``.

    Any other dtype raises :class:`TypeError` with the specific dtype name
    so the caller can diagnose.
    """
    numeric: list[str] = []
    categorical: list[str] = []
    for col in columns:
        if col not in df.columns:
            raise KeyError(f"Column '{col}' not in DataFrame.")
        series = df[col]
        if _is_numeric_like(series):
            numeric.append(col)
        elif _is_categorical_like(series):
            categorical.append(col)
        else:
            raise TypeError(
                f"Cannot classify column '{col}' with dtype '{series.dtype.name}'. "
                f"Numeric family: {sorted(_NULLABLE_INT_DTYPES | _NULLABLE_FLOAT_DTYPES | _BOOLEAN_DTYPES) + ['any int', 'any float', 'any bool']}. "
                f"Categorical family: {sorted(_STRING_DTYPES)} + ['any string-like']."
            )
    return numeric, categorical


def build_numeric_pipeline(
    *,
    impute_strategy: Literal["mean", "median", "most_frequent", "constant"] = "median",
    scale: bool = True,
) -> Pipeline:
    """Return an **unfitted** numeric pipeline."""
    steps: list[tuple[str, object]] = [
        ("imputer", SimpleImputer(strategy=impute_strategy)),
    ]
    if scale:
        steps.append(("scaler", StandardScaler()))
    return Pipeline(steps)


def build_categorical_pipeline(
    *,
    impute_strategy: Literal[
        "most_frequent", "constant"
    ] = "most_frequent",
    fill_value: str = "__missing__",
    max_categories: int | None = None,
) -> Pipeline:
    """Return an **unfitted** categorical pipeline.

    Missing values are filled with ``fill_value`` before one-hot encoding,
    so the resulting DataFrame has a stable category set. ``handle_unknown``
    is ``ignore`` so unseen categories at predict time produce all-zero
    encodings rather than errors.
    """
    encoder_kwargs: dict = {
        "handle_unknown": "ignore",
        "sparse_output": False,
    }
    if max_categories is not None:
        encoder_kwargs["max_categories"] = max_categories
    return Pipeline(
        [
            (
                "imputer",
                SimpleImputer(
                    strategy=impute_strategy,
                    fill_value=fill_value,
                ),
            ),
            ("onehot", OneHotEncoder(**encoder_kwargs)),
        ]
    )


def build_preprocessing_pipeline(
    numeric_columns: Sequence[str],
    categorical_columns: Sequence[str],
    *,
    numeric_impute: Literal[
        "mean", "median", "most_frequent", "constant"
    ] = "median",
    categorical_impute: Literal[
        "most_frequent", "constant"
    ] = "most_frequent",
    scale_numeric: bool = True,
) -> ColumnTransformer:
    """Return an **unfitted** ``ColumnTransformer`` for the given columns.

    The caller must call ``fit(X_train)`` before ``transform``.
    """
    transformers: list[tuple[str, Pipeline, list[str]]] = []
    if numeric_columns:
        transformers.append(
            (
                "numeric",
                build_numeric_pipeline(
                    impute_strategy=numeric_impute, scale=scale_numeric
                ),
                list(numeric_columns),
            )
        )
    if categorical_columns:
        transformers.append(
            (
                "categorical",
                build_categorical_pipeline(
                    impute_strategy=categorical_impute
                ),
                list(categorical_columns),
            )
        )
    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=True,
    )