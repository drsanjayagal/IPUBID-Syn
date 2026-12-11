"""E1 — Student Engagement Prediction.

Task: predict ``students.engagement_score`` (continuous, in [0, 1]).

Reported metrics
----------------
- Regression on the continuous target: RMSE, MAE, R², Spearman rho.
- Classification on the binarized target (``engagement_score >= 0.60``):
  accuracy, precision, recall, F1, MCC, ROC-AUC, PR-AUC, Brier. Predictions
  from the regressor are thresholded at 0.60; raw predictions (clipped to
  [1e-6, 1-1e-6]) serve as scores for the probability-based metrics.

Splits
------
- ``primary``: StratifiedKFold on binned target (or KFold fallback if the
  bin count is degenerate).
- ``generalization``: GroupShuffleSplit on ``university_id`` at the
  configured holdout fraction, so a university in the test set never
  appears in training.

Usage
-----
::

    python experiments/experiment_01_engagement.py --profile lightweight
    python experiments/experiment_01_engagement.py --seeds 42 43 --output-dir results/my_e1
"""

from __future__ import annotations

import argparse
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# ---- repository root bootstrap (Windows-safe) -----------------------------
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import pandas as pd
from sklearn.model_selection import (
    GroupShuffleSplit,
    KFold,
    StratifiedKFold,
)
from sklearn.pipeline import Pipeline

from src.evaluation.classification_metrics import classification_metrics
from src.evaluation.model_comparison import build_comparison_table
from src.evaluation.regression_metrics import regression_metrics
from src.feature_engineering.feature_builder import build_feature_matrix
from src.feature_engineering.preprocessing import (
    build_preprocessing_pipeline,
    split_columns_by_type,
)
from src.models import build_regressor, save_model
from src.utils.config_loader import config_hash, load_all_configs
from src.utils.hashing import sha256_file
from src.utils.io_utils import read_csv, write_csv_atomic, write_json_atomic
from src.utils.logging_utils import RunContext
from src.utils.paths import ensure_dir, resolve
from src.utils.seed_utils import child_seed

EXPERIMENT_ID = "E1"
EXPERIMENT_KEY = "experiment_01_engagement"


# ---------------------------------------------------------------------------
# Cross-validation helpers (self-contained; no dependency on statistical_analysis)
# ---------------------------------------------------------------------------

def _iter_splits(
    split_cfg: dict[str, Any],
    X: pd.DataFrame,
    y: pd.Series,
    groups: np.ndarray | None,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return a list of ``(train_idx, test_idx)`` pairs for the config."""
    strategy = str(split_cfg["strategy"])

    if strategy == "stratified_kfold":
        n_splits = int(split_cfg.get("n_splits", 5))
        shuffle = bool(split_cfg.get("shuffle", True))
        # Try to stratify on the target: binary uses y directly; continuous
        # uses quantile bins. Fall back to KFold if stratification is not
        # possible (too few distinct bins).
        strat_labels: pd.Series | np.ndarray | None
        try:
            if y.nunique(dropna=True) <= 20:
                strat_labels = y
            else:
                strat_labels = pd.qcut(y, q=n_splits, labels=False, duplicates="drop")
            if strat_labels is None or len(pd.unique(strat_labels)) < n_splits:
                strat_labels = None
        except (ValueError, TypeError):
            strat_labels = None

        if strat_labels is not None:
            splitter = StratifiedKFold(
                n_splits=n_splits, shuffle=shuffle, random_state=0
            )
            return list(splitter.split(X, strat_labels))
        splitter = KFold(n_splits=n_splits, shuffle=shuffle, random_state=0)
        return list(splitter.split(X))

    if strategy == "university_holdout":
        if groups is None:
            raise ValueError(
                "university_holdout requires a group array; students.csv "
                "did not yield a university_id column."
            )
        splitter = GroupShuffleSplit(
            n_splits=1,
            test_size=float(split_cfg.get("holdout_fraction", 0.20)),
            random_state=0,
        )
        return list(splitter.split(X, y, groups))

    raise ValueError(f"Unknown CV strategy '{strategy}'.")


# ---------------------------------------------------------------------------
# Core run function.
# ---------------------------------------------------------------------------

def run(
    *,
    config: dict[str, Any],
    data_dir: str | Path,
    output_dir: str | Path,
    seed_override: list[int] | None = None,
    resume: bool = False,
    logger=None,
) -> dict[str, Any]:
    """Run E1 and write every artifact under ``output_dir``."""
    exp_cfg = config["experiment"][EXPERIMENT_KEY]
    global_cfg = config["experiment"]["global"]
    model_cfg = config["model"]

    seeds = list(seed_override) if seed_override else list(global_cfg["seeds"])
    if not seeds:
        raise ValueError("No seeds provided and no default seeds in config.")

    out = ensure_dir(Path(output_dir))
    models_dir = ensure_dir(out / "models")

    # ---- load data ---------------------------------------------------
    data_path = Path(data_dir) / "students.csv"
    if not data_path.is_file():
        raise FileNotFoundError(f"students.csv not found: {data_path}")
    df = read_csv(data_path)

    # ---- build feature matrix ----------------------------------------
    fm = build_feature_matrix(
        dataset_name=str(exp_cfg["dataset"]),
        data=df,
        target=str(exp_cfg["target"]["column"]),
        groups=tuple(exp_cfg.get("feature_groups") or ()) or None,
        exclude=tuple(exp_cfg.get("exclude_columns") or ()),
    )
    X = fm.X
    if fm.y is None:
        raise RuntimeError("FeatureMatrix has no y; target resolution failed.")
    y = fm.y.astype(float)

    # Drop rows with NaN target (should be zero per dataset_config).
    if y.isna().any():
        mask = y.notna().to_numpy()
        X = X.loc[mask].reset_index(drop=True)
        y = y.loc[mask].reset_index(drop=True)
        df = df.loc[mask].reset_index(drop=True)
        if logger:
            logger.warning("Dropped %d rows with NaN target.", int((~mask).sum()))

    # Groups for the generalization split (university_id).
    groups: np.ndarray | None = (
        df["university_id"].astype(str).to_numpy()
        if "university_id" in df.columns
        else None
    )

    # Binarization for secondary classification metrics.
    binarize_cfg = exp_cfg["target"].get("secondary_binarization") or {}
    threshold = float(binarize_cfg.get("threshold", 0.60))
    y_bin = (y >= threshold).astype(int)

    # Feature typing for the sklearn ColumnTransformer.
    numeric_cols, categorical_cols = split_columns_by_type(X, list(X.columns))
    if logger:
        logger.info(
            "E1 dataset: n=%d, features=%d (numeric=%d, categorical=%d), "
            "target_threshold=%.2f",
            len(X), len(fm.feature_names), len(numeric_cols), len(categorical_cols),
            threshold,
        )

    models = list(exp_cfg["models"])
    splits = list(exp_cfg["splits"])
    save_models = bool(global_cfg.get("save_fitted_models", False))

    # ---- run cross-validation ----------------------------------------
    fold_rows: list[dict[str, Any]] = []
    models_saved = 0

    for split_name in splits:
        split_cfg = model_cfg["cross_validation"].get(split_name)
        if split_cfg is None:
            raise KeyError(
                f"model_config.cross_validation has no entry '{split_name}'."
            )

        for seed in seeds:
            seed_for_models = child_seed(int(seed), f"E1.model.{split_name}")
            try:
                folds = _iter_splits(split_cfg, X, y, groups)
            except Exception as exc:
                if logger:
                    logger.error(
                        "Split '%s' failed for seed %s: %s", split_name, seed, exc
                    )
                continue

            for fold_idx, (train_idx, test_idx) in enumerate(folds):
                X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
                y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
                y_bin_test = y_bin.iloc[test_idx]

                for model_name in models:
                    try:
                        estimator = build_regressor(
                            model_name, model_cfg, random_state=seed_for_models
                        )
                    except Exception as exc:
                        if logger:
                            logger.warning(
                                "Could not build regressor '%s': %s",
                                model_name, exc,
                            )
                        continue

                    preproc = build_preprocessing_pipeline(
                        numeric_columns=numeric_cols,
                        categorical_columns=categorical_cols,
                    )
                    pipe = Pipeline(
                        [("preprocessing", preproc), ("model", estimator)]
                    )

                    try:
                        pipe.fit(X_train, y_train)
                        y_pred = np.asarray(pipe.predict(X_test), dtype=float)
                    except Exception as exc:
                        if logger:
                            logger.error(
                                "Fit/predict failed for %s / %s / seed=%s / fold=%d: %s",
                                split_name, model_name, seed, fold_idx, exc,
                            )
                            logger.debug(traceback.format_exc())
                        continue

                    # Regression metrics on the continuous target.
                    reg_metrics = regression_metrics(y_test.to_numpy(), y_pred)

                    # Classification metrics on binarized target.
                    y_pred_clip = np.clip(y_pred, 1e-6, 1 - 1e-6)
                    y_pred_bin = (y_pred >= threshold).astype(int)
                    clf_metrics = classification_metrics(
                        y_bin_test.to_numpy(), y_pred_bin, y_pred_clip
                    )

                    row: dict[str, Any] = {
                        "experiment": EXPERIMENT_ID,
                        "split": split_name,
                        "seed": int(seed),
                        "fold": int(fold_idx),
                        "model": model_name,
                        "n_train": int(len(X_train)),
                        "n_test": int(len(X_test)),
                    }
                    for k, v in reg_metrics.items():
                        row[f"reg_{k}"] = v
                    for k, v in clf_metrics.items():
                        if k == "degenerate_reason":
                            continue
                        row[f"bin_{k}"] = v
                    fold_rows.append(row)

                    # Persist the last fold's pipeline as a representative model.
                    if save_models and fold_idx == len(folds) - 1:
                        model_path = (
                            models_dir
                            / f"{model_name}__{split_name}__seed{seed}.joblib"
                        )
                        try:
                            save_model(pipe, model_path)
                            models_saved += 1
                        except Exception as exc:
                            if logger:
                                logger.warning(
                                    "Could not save model %s: %s", model_path, exc
                                )

    if not fold_rows:
        raise RuntimeError(
            "E1 produced zero fold rows. Every model failed to fit on every fold. "
            "Check the logs for the underlying exceptions."
        )

    fold_df = pd.DataFrame(fold_rows)
    write_csv_atomic(fold_df, out / "fold_metrics.csv")

    # ---- aggregate per (split, model) --------------------------------
    agg = (
        fold_df.groupby(["split", "model"], as_index=False)
        .agg(
            n_folds=("fold", "size"),
            n_seeds=("seed", "nunique"),
            rmse_mean=("reg_rmse", "mean"),
            rmse_std=("reg_rmse", "std"),
            mae_mean=("reg_mae", "mean"),
            r2_mean=("reg_r2", "mean"),
            r2_std=("reg_r2", "std"),
            spearman_mean=("reg_spearman_rho", "mean"),
            bin_acc_mean=("bin_accuracy", "mean"),
            bin_f1_mean=("bin_f1", "mean"),
            bin_f1_std=("bin_f1", "std"),
            bin_roc_auc_mean=("bin_roc_auc", "mean"),
            bin_mcc_mean=("bin_mcc", "mean"),
        )
    )
    write_csv_atomic(agg, out / "aggregate_metrics.csv")

    # ---- per-split comparison tables ---------------------------------
    metric_directions = {
        "rmse_mean": "lower",
        "r2_mean": "higher",
        "spearman_mean": "higher",
        "bin_f1_mean": "higher",
        "bin_roc_auc_mean": "higher",
    }
    comparison_summary: dict[str, list[str]] = {}
    for split_name in splits:
        sub = agg[agg["split"] == split_name]
        if sub.empty:
            continue
        per_model = sub.set_index("model")[list(metric_directions)].to_dict(
            orient="index"
        )
        try:
            comp = build_comparison_table(
                per_model, metric_directions=metric_directions
            )
            write_csv_atomic(comp, out / f"comparison_{split_name}.csv")
            comparison_summary[split_name] = list(comp.index)
        except Exception as exc:
            if logger:
                logger.error(
                    "Comparison build failed for split '%s': %s", split_name, exc
                )

    # ---- run metadata ------------------------------------------------
    meta = {
        "experiment": EXPERIMENT_ID,
        "dataset": str(exp_cfg["dataset"]),
        "target": str(exp_cfg["target"]["column"]),
        "task": str(exp_cfg["target"]["task"]),
        "secondary_binarization_threshold": threshold,
        "seeds": [int(s) for s in seeds],
        "splits": splits,
        "models": models,
        "n_features": len(fm.feature_names),
        "feature_names": list(fm.feature_names),
        "n_rows_used": int(len(X)),
        "n_fold_rows": int(len(fold_df)),
        "n_models_saved": models_saved,
        "config_hash": config_hash(config),
        "data_checksum": sha256_file(data_path),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "leakage_report": fm.metadata.get("leakage_report", {}),
    }
    write_json_atomic(meta, out / "run_metadata.json")

    return {
        "experiment": EXPERIMENT_ID,
        "output_dir": str(out),
        "n_fold_rows": int(len(fold_df)),
        "n_models": int(fold_df["model"].nunique()),
        "splits": list(comparison_summary),
        "models_saved": models_saved,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="E1 — Student Engagement Prediction"
    )
    parser.add_argument("--profile", default="lightweight")
    parser.add_argument(
        "--data-dir", default=None,
        help="Override the data directory (defaults to data/synthetic/<profile>).",
    )
    parser.add_argument(
        "--output-dir", default=None,
        help="Override the output directory (defaults to results/metrics/E1_<run_id>).",
    )
    parser.add_argument(
        "--seeds", nargs="+", type=int, default=None,
        help="Override the seed list from experiment_config.yaml.",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--quiet", action="store_true", help="Suppress console logging."
    )
    args = parser.parse_args(argv)

    ctx = RunContext.start(
        prefix=f"E1_{args.profile}", to_console=not args.quiet
    )
    logger = ctx.logger("E1")

    configs = load_all_configs()
    data_dir = (
        Path(args.data_dir) if args.data_dir
        else resolve(f"data/synthetic/{args.profile}")
    )
    output_dir = (
        Path(args.output_dir) if args.output_dir
        else resolve(f"results/metrics/E1_{ctx.run_id}")
    )
    logger.info("Data dir: %s", data_dir)
    logger.info("Output dir: %s", output_dir)

    try:
        result = run(
            config=configs,
            data_dir=data_dir,
            output_dir=output_dir,
            seed_override=args.seeds,
            resume=args.resume,
            logger=logger,
        )
    except Exception as exc:
        logger.error("E1 failed: %s", exc)
        logger.debug(traceback.format_exc())
        return 1

    logger.info("E1 complete: %s", result)
    return 0


if __name__ == "__main__":
    sys.exit(main())