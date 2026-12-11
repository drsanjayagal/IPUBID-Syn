"""Statistical analysis for IPUBID-Syn.

This package operates on **already-computed** fold-level metrics files
produced by the Phase 7 experiments. It does not re-fit models, and it does
not know about datasets or schemas. Its inputs are DataFrames; its outputs
are DataFrames and JSON-serializable dicts.

Public API
----------
- :mod:`src.statistical_analysis.cross_validation` — splitter factories.
- :mod:`src.statistical_analysis.confidence_intervals` — bootstrap and t CIs.
- :mod:`src.statistical_analysis.hypothesis_testing` — paired tests + Holm.
- :mod:`src.statistical_analysis.effect_size` — Cohen's d, Cliff's delta,
  rank-biserial correlation.
- :mod:`src.statistical_analysis.robustness_analysis` — sensitivity summaries
  over the E8 robustness output.
"""

from __future__ import annotations

from .confidence_intervals import bootstrap_ci, bootstrap_ci_table, t_ci
from .cross_validation import describe_splits, make_splitter
from .effect_size import cliffs_delta, cohens_d, rank_biserial
from .hypothesis_testing import (
    holm_correction,
    mcnemar_test,
    paired_test_table,
    wilcoxon_paired,
)
from .robustness_analysis import robustness_summary

__all__ = [
    "make_splitter",
    "describe_splits",
    "bootstrap_ci",
    "bootstrap_ci_table",
    "t_ci",
    "wilcoxon_paired",
    "mcnemar_test",
    "holm_correction",
    "paired_test_table",
    "cohens_d",
    "cliffs_delta",
    "rank_biserial",
    "robustness_summary",
]