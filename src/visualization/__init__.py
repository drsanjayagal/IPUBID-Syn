"""Publication-quality visualization for IPUBID-Syn.

Design rules
------------
1. Every plotting function reads from data on disk (a CSV or DataFrame
   supplied by the caller). No plotting function generates synthetic data.

2. All style comes from ``config/visualization_config.yaml``. No function
   hardcodes a font size, colour, or DPI.

3. All figures export as PNG + PDF + SVG at the DPI declared in the config
   (default 600). This is done by the shared :func:`_save_figure` helper
   which every plotting function calls exactly once per figure.

4. Architecture diagrams (Figs 1-3) are schematics — they draw from a
   hardcoded structure dictionary and do not read any data. They are
   clearly marked as such in the code.

Public API
----------
- :mod:`src.visualization.dataset_visualization` — Figs 1-5
- :mod:`src.visualization.model_visualization` — Figs 6-9
- :mod:`src.visualization.shap_visualization` — Fig 10 (next response)
- :mod:`src.visualization.statistical_visualization` — Figs 12-13 (next response)
- :mod:`src.visualization.publication_figures` — orchestrator (next response)
"""

from __future__ import annotations

from .dataset_visualization import (
    plot_class_balance,
    plot_correlation_matrix,
    plot_dataset_distributions,
    plot_blockchain_architecture,
    plot_dataset_generation_architecture,
    plot_system_architecture,
)
from .model_visualization import (
    plot_ablation_analysis,
    plot_confusion_matrices,
    plot_model_comparison,
    plot_pr_curves,
    plot_robustness_analysis,
    plot_roc_curves,
)

__all__ = [
    # Fig 1-5
    "plot_system_architecture",
    "plot_dataset_generation_architecture",
    "plot_blockchain_architecture",
    "plot_dataset_distributions",
    "plot_correlation_matrix",
    "plot_class_balance",
    # Fig 6-12
    "plot_model_comparison",
    "plot_roc_curves",
    "plot_pr_curves",
    "plot_confusion_matrices",
    "plot_ablation_analysis",
    "plot_robustness_analysis",
]