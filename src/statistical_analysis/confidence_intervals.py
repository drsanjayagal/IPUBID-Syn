"""Bootstrap and t-based confidence intervals.

Bootstrap CI is deterministic given a seed: the seed is combined with a
canonical key derived from (group, metric) so that a model's CI for
ROC-AUC does not depend on the order in which other metrics were computed.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
import pandas as pd
from scipy import stats

from ..utils.seed_utils import child_seed

__all__ = ["bootstrap_ci", "bootstrap_ci_table", "t_ci"]


def bootstrap_ci(
    sample: np.ndarray,
    *,
    statistic: Callable[[np.ndarray], float] = np.mean,
    n_boot: int = 1000,
    level: float = 0.95,
    seed: int | None = None,
) -> tuple[float, float]:
    """Return the (lower, upper) bootstrap CI for ``statistic(sample)``.

    Parameters
    ----------
    sample:
        1-D array. NaNs are dropped before resampling.
    statistic:
        Callable accepting a 1-D ndarray, returning a float.
    n_boot:
        Number of bootstrap replicates.
    level:
        Confidence level in (0, 1).
    seed:
        Base seed. Combined with ``n_boot`` and ``level`` to make the result
        deterministic per call site.
    """
    if not (0.0 < level < 1.0):
        raise ValueError(f"level must be in (0,1), got {level}.")
    if n_boot < 1:
        raise ValueError(f"n_boot must be >= 1, got {n_boot}.")

    arr = np.asarray(sample, dtype=float).reshape(-1)
    arr = arr[np.isfinite(arr)]
    n = arr.size
    if n == 0:
        return (float("nan"), float("nan"))
    if n == 1:
        return (float(arr[0]), float(arr[0]))

    rng = np.random.default_rng(seed if seed is not None else 0)
    reps = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        try:
            reps[i] = float(statistic(arr[idx]))
        except Exception:
            reps[i] = float("nan")

    reps = reps[np.isfinite(reps)]
    if reps.size == 0:
        return (float("nan"), float("nan"))

    alpha = (1.0 - level) / 2.0
    lower = float(np.quantile(reps, alpha))
    upper = float(np.quantile(reps, 1.0 - alpha))
    return (lower, upper)


def t_ci(
    sample: np.ndarray,
    *,
    level: float = 0.95,
) -> tuple[float, float]:
    """Return the Student-t confidence interval for the sample mean.

    Returns ``(nan, nan)`` when ``n < 2``.
    """
    if not (0.0 < level < 1.0):
        raise ValueError(f"level must be in (0,1), got {level}.")
    arr = np.asarray(sample, dtype=float).reshape(-1)
    arr = arr[np.isfinite(arr)]
    n = arr.size
    if n < 2:
        return (float("nan"), float("nan"))
    mean = float(arr.mean())
    sem = float(arr.std(ddof=1) / np.sqrt(n))
    t_crit = float(stats.t.ppf(0.5 + level / 2.0, df=n - 1))
    return (mean - t_crit * sem, mean + t_crit * sem)


def bootstrap_ci_table(
    fold_metrics: pd.DataFrame,
    *,
    metric_cols: list[str],
    group_col: str = "model",
    stratify_col: str | None = "split",
    n_boot: int = 1000,
    level: float = 0.95,
    base_seed: int = 42,
    statistic: Callable[[np.ndarray], float] = np.mean,
) -> pd.DataFrame:
    """Produce a CI table for each (group, metric) combination.

    Parameters
    ----------
    fold_metrics:
        Output of any experiment's ``fold_metrics.csv``. Must contain
        ``group_col``, each metric in ``metric_cols``, and optionally
        ``stratify_col`` if a stratified summary is wanted.
    metric_cols:
        Metric column names to compute CIs for. Columns that do not exist
        in ``fold_metrics`` are silently skipped (they are missing because
        that metric was not computed for that experiment).
    group_col:
        Column used to separate groups (``"model"``).
    stratify_col:
        If given and present, CIs are computed separately per value of this
        column (e.g. per split), and the resulting ``metric`` name is
        prefixed with ``"<stratify_value>__<metric>"``. If None, CIs are
        computed on the whole ``fold_metrics`` grouped only by ``group_col``.
    n_boot, level, base_seed:
        Forwarded to :func:`bootstrap_ci`.
    statistic:
        The statistic whose CI is computed. Default is the mean.

    Returns
    -------
    DataFrame with columns ``model``, ``metric``, ``estimate``, ``ci_low``,
    ``ci_high``, ``n``, ``level``, ``statistic_name``.
    """
    required = {group_col, *metric_cols}
    missing = required - set(fold_metrics.columns)
    # metric_cols are optional (skip missing), but group_col is required.
    if group_col not in fold_metrics.columns:
        raise KeyError(f"fold_metrics missing group column '{group_col}'.")

    available_metrics = [m for m in metric_cols if m in fold_metrics.columns]
    if not available_metrics:
        return pd.DataFrame(
            columns=[
                "model", "metric", "estimate", "ci_low", "ci_high",
                "n", "level", "statistic_name",
            ]
        )

    stratify_values: list[Any]
    if stratify_col is not None and stratify_col in fold_metrics.columns:
        stratify_values = list(fold_metrics[stratify_col].dropna().unique())
    else:
        stratify_values = [None]

    stat_name = getattr(statistic, "__name__", "statistic")

    rows: list[dict[str, Any]] = []
    for strat in stratify_values:
        sub = (
            fold_metrics[fold_metrics[stratify_col] == strat]
            if strat is not None
            else fold_metrics
        )
        for model, group in sub.groupby(group_col, sort=True):
            for metric in available_metrics:
                series = group[metric].astype(float).dropna().to_numpy()
                if series.size == 0:
                    continue
                # Deterministic seed derived from (model, metric, strat).
                seed = child_seed(
                    base_seed, f"CI|{model}|{metric}|{strat}"
                )
                lo, hi = bootstrap_ci(
                    series, statistic=statistic,
                    n_boot=n_boot, level=level, seed=seed,
                )
                metric_label = (
                    f"{strat}__{metric}" if strat is not None else metric
                )
                rows.append(
                    {
                        "model": str(model),
                        "metric": metric_label,
                        "estimate": float(statistic(series)),
                        "ci_low": lo,
                        "ci_high": hi,
                        "n": int(series.size),
                        "level": float(level),
                        "statistic_name": stat_name,
                    }
                )

    return pd.DataFrame(rows)