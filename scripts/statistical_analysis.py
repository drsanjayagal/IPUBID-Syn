"""Statistical analysis CLI over Phase 7 experiment outputs.

Reads every `results/metrics/E<N>_*/fold_metrics.csv`, computes CIs and
paired tests, and writes summary CSVs under `results/statistical_tests/`.

Usage
-----
    python scripts/statistical_analysis.py
    python scripts/statistical_analysis.py --results-root results/metrics
    python scripts/statistical_analysis.py --n-boot 2000 --quiet
"""

from __future__ import annotations

import argparse
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import pandas as pd

from src.statistical_analysis.confidence_intervals import bootstrap_ci_table
from src.statistical_analysis.hypothesis_testing import paired_test_table
from src.utils.io_utils import read_csv, write_csv_atomic, write_json_atomic
from src.utils.logging_utils import RunContext
from src.utils.paths import ensure_dir, resolve

# Per-experiment analysis configuration: which metrics to summarize and which
# column is the "reference model" for paired tests.
_EXPERIMENT_CONFIG: dict[str, dict[str, Any]] = {
    "E1": {
        "metrics": ["reg_rmse", "reg_r2", "reg_spearman_rho",
                    "bin_f1", "bin_roc_auc", "bin_mcc"],
        "reference_model": None,  # chosen as best mean reg_rmse per split
        "stratify_col": "split",
        "higher_is_worse": {"reg_rmse": True},
    },
    "E2": {
        "metrics": ["accuracy", "precision", "recall", "f1",
                    "roc_auc", "pr_auc", "mcc", "brier"],
        "reference_model": None,
        "stratify_col": "split",
        "higher_is_worse": {"brier": True},
    },
    "E3": {
        "metrics": ["anom_pr_auc", "anom_precision_at_k",
                    "anom_recall_at_k", "anom_f1",
                    "roc_auc", "f1", "mcc"],
        "reference_model": None,
        "stratify_col": "split",
        "higher_is_worse": {},
    },
    "E4": {
        "metrics": ["accuracy", "f1", "roc_auc", "pr_auc", "mcc", "brier"],
        "reference_model": None,
        "stratify_col": "split",
        "higher_is_worse": {"brier": True},
    },
    "E5": {
        "metrics": ["accuracy", "precision", "recall", "f1",
                    "roc_auc", "pr_auc", "mcc", "brier"],
        "reference_model": "rule_based_baseline",
        "stratify_col": "split",
        "higher_is_worse": {"brier": True},
    },
    "E7": {
        "metrics": ["rmse", "mae", "r2", "spearman_rho"],
        "reference_model": None,
        "stratify_col": "split",
        "higher_is_worse": {"rmse": True, "mae": True},
    },
}


def _find_latest_run_dir(parent: Path) -> Path | None:
    if not parent.is_dir():
        return None
    dirs = [d for d in parent.glob("E?_*") if d.is_dir()]
    if not dirs:
        return None
    # Prefer dirs that actually have fold_metrics.csv; among those, most recent mtime.
    with_data = [d for d in dirs if (d / "fold_metrics.csv").is_file()]
    if not with_data:
        return None
    return max(with_data, key=lambda d: (d / "fold_metrics.csv").stat().st_mtime)


def _choose_reference_model(fold_metrics: pd.DataFrame, primary_metric: str,
                            direction: str) -> str:
    """Return the model with the best mean primary_metric across all folds."""
    means = fold_metrics.groupby("model")[primary_metric].mean().dropna()
    if means.empty:
        return sorted(fold_metrics["model"].dropna().unique())[0]
    if direction == "higher":
        return str(means.idxmax())
    return str(means.idxmin())


def _process_experiment(
    exp_id: str,
    exp_dir: Path,
    *,
    n_boot: int,
    logger,
) -> tuple[pd.DataFrame, pd.DataFrame] | None:
    cfg = _EXPERIMENT_CONFIG.get(exp_id)
    if cfg is None:
        return None
    metrics = cfg["metrics"]
    stratify = cfg["stratify_col"]
    higher_is_worse = cfg.get("higher_is_worse", {})

    fm_path = exp_dir / "fold_metrics.csv"
    if not fm_path.is_file():
        logger.warning("%s: fold_metrics.csv not found in %s", exp_id, exp_dir)
        return None

    fold = read_csv(fm_path)
    available_metrics = [m for m in metrics if m in fold.columns]
    if not available_metrics:
        logger.warning("%s: none of the requested metrics exist in fold_metrics", exp_id)
        return None

    # Confidence intervals
    ci_table = bootstrap_ci_table(
        fold,
        metric_cols=available_metrics,
        group_col="model",
        stratify_col=stratify,
        n_boot=n_boot,
        level=0.95,
        base_seed=42,
    )

    # Paired tests against a reference model.
    ref_model = cfg.get("reference_model")
    primary_metric = available_metrics[0]
    if ref_model is None or ref_model not in fold["model"].unique():
        direction = "lower" if higher_is_worse.get(primary_metric, False) else "higher"
        ref_model = _choose_reference_model(fold, primary_metric, direction)

    paired = paired_test_table(
        fold,
        reference_model=ref_model,
        metric_cols=available_metrics,
        split_col=stratify,
    )

    # Attach experiment id and reference name.
    if not ci_table.empty:
        ci_table["experiment"] = exp_id
        ci_table["output_dir"] = str(exp_dir)
    if not paired.empty:
        paired["experiment"] = exp_id
        paired["reference_model"] = ref_model
        paired["output_dir"] = str(exp_dir)

    logger.info(
        "%s: %d CI rows (%d models), %d paired tests (ref=%s)",
        exp_id, len(ci_table),
        int(ci_table["model"].nunique()) if not ci_table.empty else 0,
        len(paired), ref_model,
    )
    return ci_table, paired


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compute CIs and paired tests for all experiments.")
    parser.add_argument("--results-root", default=None,
                        help="Root for experiment outputs (defaults to results/metrics).")
    parser.add_argument("--output-root", default=None,
                        help="Root for statistical outputs (defaults to results/statistical_tests).")
    parser.add_argument("--n-boot", type=int, default=1000,
                        help="Bootstrap iterations per (model, metric).")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    ctx = RunContext.start(prefix="stats", to_console=not args.quiet)
    logger = ctx.logger("statistical_analysis")

    results_root = Path(args.results_root) if args.results_root else resolve("results/metrics")
    output_root = Path(args.output_root) if args.output_root else resolve("results/statistical_tests")
    ensure_dir(output_root)

    if not results_root.is_dir():
        logger.error("Results root not found: %s", results_root)
        logger.error("Run experiments first: python scripts/run_experiments.py --experiment all --profile lightweight")
        return 1

    all_ci: list[pd.DataFrame] = []
    all_paired: list[pd.DataFrame] = []
    processed: list[str] = []

    for exp_id in sorted(_EXPERIMENT_CONFIG):
        exp_dir = _find_latest_run_dir(results_root)
        # Find specifically this E<N> dir, not the latest overall.
        candidates = sorted(
            [d for d in results_root.glob(f"{exp_id}_*") if d.is_dir()],
            key=lambda d: (d / "fold_metrics.csv").stat().st_mtime
            if (d / "fold_metrics.csv").is_file() else 0,
            reverse=True,
        )
        if not candidates:
            logger.warning("%s: no output directory under %s", exp_id, results_root)
            continue
        exp_dir = candidates[0]

        try:
            result = _process_experiment(exp_id, exp_dir, n_boot=args.n_boot, logger=logger)
        except Exception as exc:
            logger.error("%s: %s", exp_id, exc)
            logger.debug(traceback.format_exc())
            continue
        if result is None:
            continue
        ci_table, paired = result
        if not ci_table.empty:
            write_csv_atomic(ci_table, output_root / f"{exp_id}_confidence_intervals.csv")
            all_ci.append(ci_table)
        if not paired.empty:
            write_csv_atomic(paired, output_root / f"{exp_id}_paired_tests.csv")
            all_paired.append(paired)
        processed.append(exp_id)

    if all_ci:
        combined_ci = pd.concat(all_ci, ignore_index=True)
        write_csv_atomic(combined_ci, output_root / "all_confidence_intervals.csv")
        logger.info("Combined CIs: %d rows", len(combined_ci))
    if all_paired:
        combined_paired = pd.concat(all_paired, ignore_index=True)
        write_csv_atomic(combined_paired, output_root / "all_paired_tests.csv")
        logger.info("Combined paired tests: %d rows", len(combined_paired))

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "results_root": str(results_root),
        "output_root": str(output_root),
        "n_boot": int(args.n_boot),
        "experiments_processed": processed,
        "n_ci_rows": int(sum(len(df) for df in all_ci)),
        "n_paired_rows": int(sum(len(df) for df in all_paired)),
    }
    write_json_atomic(summary, output_root / "summary.json")
    logger.info(
        "Done: %d experiments, %d CI rows, %d paired-test rows. Summary: %s",
        len(processed), summary["n_ci_rows"], summary["n_paired_rows"],
        output_root / "summary.json",
    )
    return 0 if processed else 1


if __name__ == "__main__":
    sys.exit(main())