"""Robustness summary statistics over E8's ``robustness.csv``.

E8 produces one row per (axis, level, fold, seed) fit. This module
aggregates into a per-(axis, level) summary with a delta-versus-reference
column, which is what the manuscript's robustness figure (Fig 12) plots.

Reference levels
----------------
Each axis has a "no perturbation" reference level:

- ``seed_variation``: the first seed in the axis's configured seeds
- ``noise_injection``: level 0.0
- ``subsampling``: level 1.0 (full training set)
- ``distribution_shift``: level 0.0 (no shift)
- any other axis: the minimum level by absolute value, or the first level if
  all levels are equally distant from zero

If the reference level is absent from the input (e.g. seed_variation had
only seed 43 run), :func:`robustness_summary` uses the minimum-level row as
the baseline and reports this in the metadata dict.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

__all__ = ["robustness_summary"]


_REFERENCE_LEVEL: dict[str, float] = {
    "noise_injection": 0.0,
    "subsampling": 1.0,
    "distribution_shift": 0.0,
}


def _reference_level(axis: str, levels: list[float]) -> float:
    if axis in _REFERENCE_LEVEL:
        target = _REFERENCE_LEVEL[axis]
        if target in levels:
            return target
    if axis == "seed_variation":
        return min(levels)
    # Fallback: level closest to zero
    return float(min(levels, key=abs))


def robustness_summary(
    robustness_df: pd.DataFrame,
    *,
    metric_col: str = "rmse",
    higher_is_worse: bool = True,
) -> dict[str, Any]:
    """Aggregate E8 robustness output.

    Parameters
    ----------
    robustness_df:
        Output of E8's ``robustness.csv`` (or equivalent schema). Must
        contain ``axis``, ``level``, and ``metric_col``.
    metric_col:
        Column to summarize. Default ``"rmse"``.
    higher_is_worse:
        If True, positive deltas indicate degraded performance. If False,
        positive deltas indicate improved performance. This only affects the
        sign of the ``delta_vs_reference`` column, not its magnitude.

    Returns
    -------
    Dict with keys:

    - ``table``: DataFrame with columns ``axis``, ``level``, ``n_fits``,
      ``mean``, ``std``, ``reference_level``, ``reference_mean``,
      ``delta_vs_reference``, ``relative_change_pct``, ``has_reference``.
    - ``metadata``: dict with the reference level used per axis and a flag
      per axis indicating whether the reference row was present in the input.
    """
    for col in ("axis", "level", metric_col):
        if col not in robustness_df.columns:
            raise KeyError(f"robustness_df missing required column '{col}'.")

    rows: list[dict[str, Any]] = []
    metadata: dict[str, Any] = {"reference_levels": {}, "reference_present": {}}

    for axis, group in robustness_df.groupby("axis", sort=True):
        levels = sorted({float(x) for x in group["level"].unique()})
        if not levels:
            continue
        ref_level = _reference_level(str(axis), levels)
        ref_row = group[np.isclose(group["level"].astype(float), ref_level)]
        has_reference = not ref_row.empty
        ref_mean = float(ref_row[metric_col].astype(float).mean()) if has_reference else float("nan")
        metadata["reference_levels"][str(axis)] = ref_level
        metadata["reference_present"][str(axis)] = bool(has_reference)

        for level in levels:
            sub = group[np.isclose(group["level"].astype(float), level)]
            values = sub[metric_col].astype(float).dropna().to_numpy()
            if values.size == 0:
                continue
            mean = float(values.mean())
            std = float(values.std(ddof=1)) if values.size > 1 else 0.0
            delta = (
                mean - ref_mean if np.isfinite(ref_mean) else float("nan")
            )
            if not higher_is_worse:
                delta = -delta
            rel = (
                (delta / ref_mean * 100.0)
                if np.isfinite(ref_mean) and ref_mean != 0.0
                else float("nan")
            )
            rows.append(
                {
                    "axis": str(axis),
                    "level": float(level),
                    "n_fits": int(values.size),
                    "mean": mean,
                    "std": std,
                    "reference_level": float(ref_level),
                    "reference_mean": ref_mean,
                    "delta_vs_reference": delta,
                    "relative_change_pct": rel,
                    "has_reference": bool(has_reference),
                }
            )

    table = pd.DataFrame(rows).sort_values(["axis", "level"]).reset_index(drop=True)
    return {"table": table, "metadata": metadata}