"""E2 — Marketing Conversion Prediction.

Task: predict ``marketing_campaigns.converted`` (binary).

Reported metrics
----------------
accuracy, precision, recall, F1, MCC, ROC-AUC, PR-AUC, Brier. Predictions
are thresholded at 0.5; probabilities come from ``predict_proba`` when the
estimator supports it. Estimators without ``predict_proba`` (SVM with
``probability=False``) fall back to ``decision_function`` scores, which
ROC-AUC accepts.

Splits
------
- ``primary``: StratifiedKFold on ``converted``.
- ``secondary``: TimeSeriesSplit on ``campaign_date``. The dataset is sorted
  chronologically before splitting. Earlier days train the model; later
  days test it. This is the temporal generalization check.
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
    KFold,
    StratifiedKFold,
    TimeSeriesSplit,
)
from sklearn.pipeline import Pipeline

from src.evaluation.classification_metrics import classification_metrics
from src.evaluation.model_comparison import build_comparison_table
from src.feature_engineering.feature_builder import build_feature_matrix
from src.feature_engineering.preprocessing import (
    build_preprocessing_pipeline,
    split_columns_by_type,
)
from src.models import build_classifier, save_model
from src.utils.config_loader import config_hash, load_all_configs
from src.utils.hashing import sha256_file
from src.utils.io_utils import read_csv, write_csv_atomic, write_json_atomic
from src.utils.logging_utils import RunContext
from src.utils.paths import ensure_dir, resolve
from src.utils.seed_utils import child_seed

EXPERIMENT_ID = "E2"
EXPERIMENT_KEY = "experiment_02_marketing"


# ---------------------------------------------------------------------------
# Cross-validation helpers
# ---------------------------------------------------------------------------

def _iter_splits(
    split_cfg: dict[str, Any],
    X: pd.DataFrame,
    y: pd.Series,
    time_values: pd.Series | None,
) -> tuple[pd.DataFrame, pd.Series, list[tuple[np.ndarray, np.ndarray]]]:
    """Return ``(X_sorted, y_sorted, folds)`` for the given split config.

    For time_series_split, the data is sorted chronologically before
    splitting. For other strategies, X and y are returned unchanged.
    """
    strategy = str(split_cfg["strategy"])

    if strategy == "stratified_kfold":
        n_splits = int(split_cfg.get("n_splits", 5))
        shuffle = bool(split_cfg.get("shuffle", True))
        # ``converted`` is binary, so stratify directly on y.
        if int(y.nunique(dropna=True)) >= n_splits:
            splitter = StratifiedKFold(
                n_splits=n_splits, shuffle=shuffle, random_state=0
            )
            return X, y, list(splitter.split(X, y))
        # Fall back to KFold if binary target has fewer distinct values
        # than requested folds (shouldn't happen for ``converted`` but
        # included defensively).
        splitter = KFold(n_splits=n_splits, shuffle=shuffle, random_state=0)
        return X, y, list(splitter.split(X))

    if strategy == "time_series_split":
        if time_values is None:
            raise ValueError(
                "time_series_split requires the 'campaign_date' column, "
                "which is not present in this dataset."
            )
        n_splits = int(split_cfg.get("n_splits", 3))
        # Sort chronologically; ties broken by original row order.
        order = np.argsort(
            pd.to_datetime(time_values).to_numpy(), kind="stable"
        )
        X_sorted = X.iloc[order].reset_index(drop=True)
        y_sorted = y.iloc[order].reset_index(drop=True)
        splitter = TimeSeriesSplit(n_splits=n_splits)
        return X_sorted, y_sorted, list(splitter.split(X_sorted))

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
    """Run E2 and write every artifact under ``output_dir``."""
    exp_cfg = config["experiment"][EXPERIMENT_KEY]
    global_cfg = config["experiment"]["global"]
    model_cfg = config["model"]

    seeds = list(seed_override) if seed_override else list(global_cfg["seeds"])
    if not seeds:
        raise ValueError("No seeds provided and no default seeds in config.")

    out = ensure_dir(Path(output_dir))
    models_dir = ensure_dir(out / "models")

    # ---- load data ---------------------------------------------------
    data_path = Path(data_dir) / "marketing_campaigns.csv"
    if not data_path.is_file():
        raise FileNotFoundError(f"marketing_campaigns.csv not found: {data_path}")
    df = read_csv(data_path, parse_dates=["campaign_date"])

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
    # ``converted`` is boolean; cast to int 0/1 for sklearn.
    y_raw = fm.y
    mask = y_raw.notna().to_numpy()
    y = pd.Series(y_raw.astype("Float64").astype(float).fillna(0.0) >= 0.5).astype(int)
    if not mask.all():
        X = X.loc[mask].reset_index(drop=True)
        y = y.loc[mask].reset_index(drop=True)
        df = df.loc[mask].reset_index(drop=True)
        if logger:
            logger.warning("Dropped %d rows with NaN target.", int((~mask).sum()))

    if y.nunique() < 2:
        raise RuntimeError(
            f"Target 'converted' has only {y.nunique()} class(es); classification "
            f"is undefined. Check the generated data."
        )

    # Time values for TimeSeriesSplit. ``campaign_date`` is not a feature
    # (it has role TIME), but it is needed as a split coordinate.
    time_values: pd.Series | None = (
        df["campaign_date"] if "campaign_date" in df.columns else None
    )

    numeric_cols, categorical_cols = split_columns_by_type(X, list(X.columns))
    if logger:
        logger.info(
            "E2 dataset: n=%d, features=%d (numeric=%d, categorical=%d), "
            "positive_rate=%.3f",
            len(X), len(fm.feature_names), len(numeric_cols), len(categorical_cols),
            float(y.mean()),
        )

    models = list(exp_cfg["models"])
    splits = list(exp_cfg["splits"])
    save_models = bool(global_cfg.get("save_fitted_models", False))

    fold_rows: list[dict[str, Any]] = []
    models_saved = 0

    for split_name in splits:
        split_cfg = model_cfg["cross_validation"].get(split_name)
        if split_cfg is None:
            raise KeyError(
                f"model_config.cross_validation has no entry '{split_name}'."
            )

        for seed in seeds:
            seed_for_models = child_seed(int(seed), f"E2.model.{split_name}")
            try:
                X_sorted, y_sorted, folds = _iter_splits(
                    split_cfg, X, y, time_values
                )
            except Exception as exc:
                if logger:
                    logger.error(
                        "Split '%s' failed for seed %s: %s", split_name, seed, exc
                    )
                continue

            for fold_idx, (train_idx, test_idx) in enumerate(folds):
                X_train, X_test = X_sorted.iloc[train_idx], X_sorted.iloc[test_idx]
                y_train, y_test = y_sorted.iloc[train_idx], y_sorted.iloc[test_idx]

                for model_name in models:
                    try:
                        estimator = build_classifier(
                            model_name, model_cfg, random_state=seed_for_models
                        )
                    except Exception as exc:
                        if logger:
                            logger.warning(
                                "Could not build classifier '%s': %s",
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
                        if hasattr(pipe, "predict_proba"):
                            y_prob = np.asarray(pipe.predict_proba(X_test))[:, 1]
                        elif hasattr(pipe, "decision_function"):
                            df_scores = np.asarray(pipe.decision_function(X_test))
                            # Map to [0, 1] via rank transform for stable
                            # probability-like scores.
                            ranks = pd.Series(df_scores).rank(method="average")
                            y_prob = (ranks / (len(ranks) + 1)).to_numpy()
                        else:
                            y_prob = None
                        y_pred = np.asarray(pipe.predict(X_test)).astype(int)
                    except Exception as exc:
                        if logger:
                            logger.error(
                                "Fit/predict failed for %s / %s / seed=%s / "
                                "fold=%d: %s",
                                split_name, model_name, seed, fold_idx, exc,
                            )
                            logger.debug(traceback.format_exc())
                        continue

                    metrics = classification_metrics(
                        y_test.to_numpy(), y_pred, y_prob
                    )

                    row: dict[str, Any] = {
                        "experiment": EXPERIMENT_ID,
                        "split": split_name,
                        "seed": int(seed),
                        "fold": int(fold_idx),
                        "model": model_name,
                        "n_train": int(len(X_train)),
                        "n_test": int(len(X_test)),
                        "train_positive_rate": float(y_train.mean()),
                        "test_positive_rate": float(y_test.mean()),
                    }
                    for k, v in metrics.items():
                        if k == "degenerate_reason":
                            row["degenerate_reason"] = v
                        else:
                            row[k] = v
                    fold_rows.append(row)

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
            "E2 produced zero fold rows. Every model failed to fit on every fold. "
            "Check the logs."
        )

    fold_df = pd.DataFrame(fold_rows)
    write_csv_atomic(fold_df, out / "fold_metrics.csv")

    # ---- aggregate per (split, model) --------------------------------
    agg = (
        fold_df.groupby(["split", "model"], as_index=False)
        .agg(
            n_folds=("fold", "size"),
            n_seeds=("seed", "nunique"),
            accuracy_mean=("accuracy", "mean"),
            accuracy_std=("accuracy", "std"),
            precision_mean=("precision", "mean"),
            recall_mean=("recall", "mean"),
            f1_mean=("f1", "mean"),
            f1_std=("f1", "std"),
            mcc_mean=("mcc", "mean"),
            roc_auc_mean=("roc_auc", "mean"),
            roc_auc_std=("roc_auc", "std"),
            pr_auc_mean=("pr_auc", "mean"),
            brier_mean=("brier", "mean"),
        )
    )
    write_csv_atomic(agg, out / "aggregate_metrics.csv")

    metric_directions = {
        "accuracy_mean": "higher",
        "f1_mean": "higher",
        "roc_auc_mean": "higher",
        "pr_auc_mean": "higher",
        "mcc_mean": "higher",
        "brier_mean": "lower",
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

    meta = {
        "experiment": EXPERIMENT_ID,
        "dataset": str(exp_cfg["dataset"]),
        "target": str(exp_cfg["target"]["column"]),
        "task": str(exp_cfg["target"]["task"]),
        "seeds": [int(s) for s in seeds],
        "splits": splits,
        "models": models,
        "n_features": len(fm.feature_names),
        "feature_names": list(fm.feature_names),
        "n_rows_used": int(len(X)),
        "overall_positive_rate": float(y.mean()),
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
        description="E2 — Marketing Conversion Prediction"
    )
    parser.add_argument("--profile", default="lightweight")
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    ctx = RunContext.start(
        prefix=f"E2_{args.profile}", to_console=not args.quiet
    )
    logger = ctx.logger("E2")

    configs = load_all_configs()
    data_dir = (
        Path(args.data_dir) if args.data_dir
        else resolve(f"data/synthetic/{args.profile}")
    )
    output_dir = (
        Path(args.output_dir) if args.output_dir
        else resolve(f"results/metrics/E2_{ctx.run_id}")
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
        logger.error("E2 failed: %s", exc)
        logger.debug(traceback.format_exc())
        return 1

    logger.info("E2 complete: %s", result)
    return 0


if __name__ == "__main__":
    sys.exit(main())