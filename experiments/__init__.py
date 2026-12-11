"""IPUBID-Syn experiment executables.

Each module in this package corresponds to one experiment (E1-E9) and
exposes a ``run()`` function with the signature:

    run(*, config, data_dir, output_dir, seed_override, resume, logger)

E6 has an additional required keyword argument ``models_root``.

This ``__init__`` deliberately does NOT import any experiment submodule at
package load time. Importing an experiment module triggers its heavy
dependencies (sklearn, shap, xgboost, ...). ``scripts/run_experiments.py``
imports each module explicitly when it needs them, and every experiment
file also supports direct execution via
``python experiments/experiment_XX_<name>.py``.

The tuple :data:`EXPERIMENT_MODULES` lists the filenames as plain strings,
without importing them, so that this package remains importable with only
standard-library dependencies.
"""

from __future__ import annotations

EXPERIMENT_MODULES: tuple[str, ...] = (
    "experiment_01_engagement",
    "experiment_02_marketing",
    "experiment_03_blockchain",
    "experiment_04_tokenomics",
    "experiment_05_defi",
    "experiment_06_explainability",
    "experiment_07_integrated_dss",
    "experiment_08_robustness",
    "experiment_09_ablation",
)

__all__ = ["EXPERIMENT_MODULES"]