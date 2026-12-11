"""Loyalty analytics: participation, retention, cohort association.

Retention is ``students.retention_status`` (POST_OUTCOME, target for E4).
Token activity is measured per student from ``token_transactions``. The
association tests here describe the relationship; they do not establish
causality, and this is stated in the returned tables' metadata comments.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, spearmanr

from ..utils.io_utils import read_csv

__all__ = [
    "participation_by_university",
    "retention_by_participation_quartile",
    "cohort_retention_association",
    "RetentionAssociationReport",
]


def _load_tokens(data: pd.DataFrame | str | Path) -> pd.DataFrame:
    if isinstance(data, pd.DataFrame):
        df = data.copy()
    else:
        df = read_csv(data)
    required = {"university_id", "student_id", "token_tx_id"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"token data missing columns: {sorted(missing)}")
    return df


def _load_students(data: pd.DataFrame | str | Path) -> pd.DataFrame:
    if isinstance(data, pd.DataFrame):
        df = data.copy()
    else:
        df = read_csv(data)
    required = {"student_id", "university_id", "retention_status"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"students data missing columns: {sorted(missing)}")
    return df


def participation_by_university(
    tokens: pd.DataFrame | str | Path,
    students: pd.DataFrame | str | Path,
) -> pd.DataFrame:
    """Fraction of students who initiated at least one token transaction.

    Columns: ``university_id``, ``n_students``, ``n_participants``,
    ``participation_rate``. Universities with zero students do not appear.
    """
    tok = _load_tokens(tokens)
    stu = _load_students(students)

    participants = tok.groupby("university_id")["student_id"].nunique()
    totals = stu.groupby("university_id")["student_id"].nunique()

    df = pd.DataFrame(
        {
            "n_students": totals,
            "n_participants": participants.reindex(totals.index).fillna(0).astype(int),
        }
    ).reset_index()
    df["participation_rate"] = (
        df["n_participants"] / df["n_students"].where(df["n_students"] > 0, np.nan)
    )
    return df.sort_values("university_id").reset_index(drop=True)


def retention_by_participation_quartile(
    tokens: pd.DataFrame | str | Path,
    students: pd.DataFrame | str | Path,
    *,
    n_quartiles: int = 4,
) -> pd.DataFrame:
    """Retention rate by quartile of token-transaction count.

    Students with zero token transactions are included in the lowest
    quartile explicitly (they have token count = 0, which places them in
    the bottom). If ``n_quartiles`` does not divide cleanly, ``pd.qcut``
    with ``duplicates='drop'`` may yield fewer bins; the function returns
    however many bins were produced, labelled by their lower bound.
    """
    if n_quartiles < 2:
        raise ValueError(f"n_quartiles must be >= 2, got {n_quartiles}.")

    tok = _load_tokens(tokens)
    stu = _load_students(students)

    counts = tok.groupby("student_id")["token_tx_id"].count().rename("token_count")
    merged = stu.merge(counts, on="student_id", how="left")
    merged["token_count"] = merged["token_count"].fillna(0).astype(int)
    merged["_retained"] = (
        merged["retention_status"].astype("Float64").astype(float).fillna(0.0)
    )

    if merged["token_count"].nunique() < n_quartiles:
        # Not enough distinct values; degrade gracefully to bins by value.
        merged["_bin"] = merged["token_count"]
    else:
        merged["_bin"] = pd.qcut(
            merged["token_count"], q=n_quartiles, duplicates="drop", labels=False
        )

    grouped = merged.groupby("_bin", dropna=False).agg(
        n_students=("_retained", "size"),
        n_retained=("_retained", "sum"),
        token_count_min=("token_count", "min"),
        token_count_max=("token_count", "max"),
        token_count_mean=("token_count", "mean"),
    )
    grouped["retention_rate"] = (
        grouped["n_retained"] / grouped["n_students"].where(
            grouped["n_students"] > 0, np.nan
        )
    )
    return grouped.reset_index(drop=False).rename(columns={"_bin": "bin"}).reset_index(
        drop=True
    )


@dataclass(frozen=True)
class RetentionAssociationReport:
    """Descriptive association between token participation and retention."""

    chi2_stat: float
    chi2_pvalue: float
    chi2_dof: int
    spearman_rho: float
    spearman_pvalue: float
    n_students: int
    n_participants: int
    retention_rate_participants: float
    retention_rate_non_participants: float

    def as_dict(self) -> dict:
        return {
            "chi2_stat": self.chi2_stat,
            "chi2_pvalue": self.chi2_pvalue,
            "chi2_dof": self.chi2_dof,
            "spearman_rho": self.spearman_rho,
            "spearman_pvalue": self.spearman_pvalue,
            "n_students": self.n_students,
            "n_participants": self.n_participants,
            "retention_rate_participants": self.retention_rate_participants,
            "retention_rate_non_participants": self.retention_rate_non_participants,
            "note": (
                "Descriptive association only. No causal claim is made. "
                "Formal inference is performed in Phase 8."
            ),
        }


def cohort_retention_association(
    tokens: pd.DataFrame | str | Path,
    students: pd.DataFrame | str | Path,
) -> RetentionAssociationReport:
    """Chi-square and Spearman test of token participation vs. retention.

    - Participation is defined as ``n_transactions >= 1``.
    - Chi-square is on the 2x2 table (participated, retained).
    - Spearman is on the raw transaction count vs. retention (0/1).
    """
    tok = _load_tokens(tokens)
    stu = _load_students(students)

    counts = tok.groupby("student_id")["token_tx_id"].count().rename("token_count")
    merged = stu.merge(counts, on="student_id", how="left")
    merged["token_count"] = merged["token_count"].fillna(0).astype(int)
    merged["participated"] = (merged["token_count"] >= 1).astype(int)
    merged["retained"] = (
        merged["retention_status"].astype("Float64").astype(float).fillna(0.0)
    )

    n_students = int(len(merged))
    n_participants = int(merged["participated"].sum())

    # 2x2 chi-square.
    table = pd.crosstab(merged["participated"], merged["retained"])
    for idx in (0, 1):
        if idx not in table.index:
            table.loc[idx, :] = 0
    for col in (0.0, 1.0):
        if col not in table.columns:
            table[col] = 0
    table = table.sort_index().sort_index(axis=1)

    if table.values.sum() > 0 and (table.sum(axis=0) > 0).all() and (table.sum(axis=1) > 0).all():
        chi2, pval, dof, _ = chi2_contingency(table.values)
    else:
        chi2, pval, dof = float("nan"), float("nan"), 0

    # Spearman on (token_count, retained), pairwise complete.
    mask = merged["token_count"].notna() & merged["retained"].notna()
    if int(mask.sum()) >= 3:
        rho, rho_p = spearmanr(merged.loc[mask, "token_count"], merged.loc[mask, "retained"])
    else:
        rho, rho_p = float("nan"), float("nan")

    ret_part = float(
        merged.loc[merged["participated"] == 1, "retained"].mean()
        if (merged["participated"] == 1).any() else float("nan")
    )
    ret_non = float(
        merged.loc[merged["participated"] == 0, "retained"].mean()
        if (merged["participated"] == 0).any() else float("nan")
    )

    return RetentionAssociationReport(
        chi2_stat=float(chi2),
        chi2_pvalue=float(pval),
        chi2_dof=int(dof),
        spearman_rho=float(rho),
        spearman_pvalue=float(rho_p),
        n_students=n_students,
        n_participants=n_participants,
        retention_rate_participants=ret_part,
        retention_rate_non_participants=ret_non,
    )