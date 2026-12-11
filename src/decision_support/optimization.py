"""Budget allocation via linear programming.

Formulation
-----------
Let ``r_i`` be the expected return per unit of budget for university ``i``
(supplied by the caller, typically derived from a fitted marketing or
performance model), ``B`` the total budget, and ``[lo_i, hi_i]`` the
per-university allocation bounds.

    maximize   sum_i r_i * x_i
    subject to sum_i x_i <= B
               lo_i <= x_i <= hi_i   for every i
               x_i >= 0

This is a standard linear program (fractional knapsack). Because the
objective and constraints are linear, ``scipy.optimize.linprog`` finds the
global optimum.

Rounding
--------
LP solutions are continuous. The function rounds allocations to 2 decimals
(INR paise) and, if rounding pushes the total over the budget, trims the
smallest allocations iteratively until the budget is satisfied. Any
allocation reduced to below its lower bound triggers a final feasibility
check that raises a clear error rather than silently violating a constraint.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import linprog

__all__ = ["allocate_budget"]


def allocate_budget(
    df: pd.DataFrame,
    *,
    budget: float,
    return_column: str,
    id_column: str = "university_id",
    min_per_university: float = 0.0,
    max_per_university: float | None = None,
    round_to: int = 2,
) -> pd.DataFrame:
    """Allocate ``budget`` across the rows of ``df`` to maximize expected return.

    Parameters
    ----------
    df:
        One row per entity to allocate across. Typically a per-university
        summary built from a fitted model's expected returns. Duplicates on
        ``id_column`` are rejected because each entity must be a unique row.
    budget:
        Total budget to allocate. Must be positive.
    return_column:
        Column in ``df`` giving the expected return **per unit of budget**
        for each entity. Values must be non-negative and finite.
    id_column:
        Column giving the entity identifier. Default ``"university_id"``.
    min_per_university:
        Lower bound on each allocation. Default 0.0.
    max_per_university:
        Upper bound on each allocation. Default None (no cap, other than the
        natural budget constraint).
    round_to:
        Decimal places to round allocations to. Default 2 (INR paise).

    Returns
    -------
    DataFrame with one row per input entity, columns:

    - ``id_column``
    - ``allocated``: the allocated budget (rounded)
    - ``expected_return``: ``allocated * return_column``
    - ``roi``: ``expected_return / allocated`` (= return_column for
      allocated > 0, NaN otherwise)
    """
    if budget <= 0:
        raise ValueError(f"budget must be positive, got {budget}.")
    if return_column not in df.columns:
        raise KeyError(f"return_column '{return_column}' not in df.")
    if id_column not in df.columns:
        raise KeyError(f"id_column '{id_column}' not in df.")
    if df[id_column].duplicated().any():
        raise ValueError(f"id_column '{id_column}' has duplicate values; each entity must appear once.")
    if len(df) == 0:
        raise ValueError("df must contain at least one row.")
    if round_to < 0:
        raise ValueError(f"round_to must be >= 0, got {round_to}.")

    r = df[return_column].astype(float).to_numpy()
    if not np.all(np.isfinite(r)):
        raise ValueError(f"return_column '{return_column}' contains non-finite values.")
    if np.any(r < 0):
        raise ValueError(f"return_column '{return_column}' contains negative values.")
    if min_per_university < 0:
        raise ValueError(f"min_per_university must be >= 0, got {min_per_university}.")
    if max_per_university is not None and max_per_university < min_per_university:
        raise ValueError(
            f"max_per_university ({max_per_university}) < "
            f"min_per_university ({min_per_university})."
        )
    if min_per_university * len(df) > budget:
        raise ValueError(
            f"Feasibility violation: min_per_university * n_entities "
            f"({min_per_university} * {len(df)} = "
            f"{min_per_university * len(df)}) > budget ({budget})."
        )

    n = len(df)
    hi = max_per_university if max_per_university is not None else budget
    bounds = [(float(min_per_university), float(hi))] * n

    # linprog minimizes c^T x. To maximize r^T x, minimize -r^T x.
    c = -r
    A_ub = np.ones((1, n), dtype=float)
    b_ub = np.array([float(budget)])

    result = linprog(
        c,
        A_ub=A_ub,
        b_ub=b_ub,
        bounds=bounds,
        method="highs",
    )
    if not result.success:
        raise RuntimeError(
            f"LP infeasible: {result.message}. "
            f"Check budget ({budget}), min ({min_per_university}), "
            f"max ({max_per_university}), n_entities ({n})."
        )

    alloc = np.asarray(result.x, dtype=float)
    alloc_rounded = np.round(alloc, int(round_to))

    # Enforce the budget after rounding. Trim the smallest allocations
    # iteratively until the sum is under budget. Because the LP solution is
    # already ≤ budget and rounding adds at most 0.5 * 10^-round_to per
    # entity, this loop terminates in a few iterations.
    total = float(alloc_rounded.sum())
    if total > budget:
        over = total - budget
        order = np.argsort(alloc_rounded)
        for idx in order:
            if over <= 0:
                break
            reducible = alloc_rounded[idx] - min_per_university
            if reducible <= 0:
                continue
            trim = min(reducible, over)
            alloc_rounded[idx] -= trim
            over -= trim
        # Recheck feasibility.
        if alloc_rounded.sum() > budget + 1e-6:
            raise RuntimeError(
                "Post-rounding allocation still exceeds budget. "
                "This indicates a rounding-feasibility conflict; "
                "reduce round_to or raise budget by a small epsilon."
            )
        # If trimming pushed anyone below their minimum, that is a feasibility
        # failure we must surface rather than hide.
        if np.any(alloc_rounded < min_per_university - 1e-9):
            raise RuntimeError(
                "Post-rounding allocation violated min_per_university. "
                "Choose a min that leaves rounding slack."
            )

    expected_return = alloc_rounded * r
    roi = np.divide(
        expected_return,
        alloc_rounded,
        out=np.full_like(expected_return, np.nan),
        where=alloc_rounded > 0,
    )

    return pd.DataFrame(
        {
            id_column: df[id_column].to_numpy(),
            "allocated": alloc_rounded,
            "expected_return": expected_return,
            "roi": roi,
        }
    )