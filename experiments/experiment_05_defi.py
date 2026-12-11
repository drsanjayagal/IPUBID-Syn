"""E5 — DeFi Financial Risk Prediction.

Task: predict ``defi_transactions.financial_risk_label`` (binary, ~8% positive).

Feature set
-----------
:func:`src.defi.risk_engine.engineered_features` returns a fully numeric
matrix derived from the FEATURE-role columns of DEFI_TRANSACTIONS. It
excludes ``financial_risk_label`` (target) and ``transaction_anomaly``
(audit) by construction — see the module's hardcoded FEATURE_COLUMNS.

Rule-based baseline
-------------------
:func:`src.defi.risk_engine.rule_based_risk_score` produces a transparent
linear score over the same features. To compare it with classifiers in
the model comparison table, it is thresholded at the (1 - positive_rate)
quantile so it produces the same 8% positive rate as the fitted models.
This is the reference "human-designed rule" in the comparison.

Anomaly detection
-----------------
The three anomaly detectors are run in an unsupervised fashion and
reported separately. Their target is ``transaction_anomaly`` (the audit
column), not ``financial_risk_label``, because they detect anomalous
structure, not financial risk. Including this separation is important: an
anomaly detector that happens to correlate with financial_risk_label is
useful but is not the same task.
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
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import Pipeline

from src.defi.defi_evaluation import calibration_table
from src.defi.risk_engine import engineered_features, rule_based_risk_score
from src.evaluation.anomaly_metrics import (
    anomaly_metrics_at_threshold,
    precision_at_k,
    recall_at_k,
)
from src.evaluation.classification_metrics import classification_metrics
from src.evaluation.model_comparison import build_comparison_table
from src.feature_engineering.preprocessing import (
    build_preprocessing_pipeline,
    split_columns_by_type,
)
from src.models import build_anomaly_model, build_classifier, save_model
from src.utils.config_loader import config_hash, load_all_configs
from src.utils.hashing import sha256_file
from src.utils.io_utils import read_csv, write_csv_atomic, write_json_atomic
from src.utils.logging_utils import RunContext
from src.utils.paths import ensure_dir, resolve
from src.utils.seed_utils import child_seed

EXPERIMENT_ID = "E5"
EXPERIMENT_KEY = "experiment_05_defi"


def _iter_splits(
    split_cfg: dict[str, Any],
    X: pd.DataFrame,
    y: pd.Series,
    groups: np.ndarray | None,
) -> list[tuple[np.ndarray, np.ndarray]]:
    from sklearn.model_selection import GroupShuffleSplit
    strategy = str(split_cfg["strategy"])
    if strategy == "stratified_kfold":
        n_splits = int(split_cfg.get("n_splits", 5))
        shuffle = bool(split_cfg.get("shuffle", True))
        if int(y.nunique()) >= n_splits:
            splitter = StratifiedKFold(n_splits=n_splits, shuffle=shuffle, random_state=0)
            return list(splitter.split(X, y))
        splitter = KFold(n_splits=n_splits, shuffle=shuffle, random_state=0)
        return list(splitter.split(X))
    if strategy == "university_holdout":
        if groups is None:
            raise ValueError("university_holdout requires group labels.")
        splitter = GroupShuffleSplit(
            n_splits=1, test_size=float(split_cfg.get("holdout_fraction", 0.20)),
            random_state=0,
        )
        return list(splitter.split(X, y, groups))
    raise ValueError(f"E5 does not support split strategy '{strategy}'.")


def _proba(pipe: Pipeline, X_test: pd.DataFrame) -> np.ndarray:
    if hasattr(pipe, "predict_proba"):
        return np.asarray(pipe.predict_proba(X_test))[:, 1]
    if hasattr(pipe, "decision_function"):
        s = np.asarray(pipe.decision_function(X_test))
        ranks = pd.Series(s).rank(method="average")
        return (ranks / (len(ranks) + 1)).to_numpy()
    return np.zeros(len(X_test), dtype=float)


def _evaluate_rule_baseline(
    rule_score: np.ndarray, y_test: np.ndarray, positive_rate: float
) -> dict[str, Any]:
    """Threshold the rule at its (1 - positive_rate) quantile and score it."""
    if len(rule_score) == 0:
        return classification_metrics(np.array([]), np.array([]), np.array([]))
    threshold = float(np.quantile(rule_score, 1.0 - positive_rate))
    y_pred = (rule_score > threshold).astype(int)
    # For probability-like metrics, use the rank-normalized score.
    ranks = pd.Series(rule_score).rank(method="average")
    y_prob = (ranks / (len(ranks) + 1)).to_numpy()
    m = classification_metrics(y_test, y_pred, y_prob)
    m["rule_threshold"] = threshold
    return m


def _evaluate_detector_for_anomaly(
    detector, X_train_arr: np.ndarray, X_test_arr: np.ndarray, y_test_anom: np.ndarray,
    contamination: float,
) -> dict[str, Any]:
    detector.fit(X_train_arr)
    train_scores = np.asarray(detector.decision_function(X_train_arr), dtype=float).reshape(-1)
    test_scores = np.asarray(detector.decision_function(X_test_arr), dtype=float).reshape(-1)
    threshold = float(np.quantile(train_scores, 1.0 - contamination))
    m = anomaly_metrics_at_threshold(test_scores, y_test_anom, threshold=threshold)
    n = len(test_scores)
    k = max(1, min(n, int(round(contamination * n))))
    m["precision_at_k"] = precision_at_k(test_scores, y_test_anom, k)
    m["recall_at_k"] = recall_at_k(test_scores, y_test_anom, k)
    m["k"] = k
    m["threshold"] = threshold
    return m


def run(
    *,
    config: dict[str, Any],
    data_dir: str | Path,
    output_dir: str | Path,
    seed_override: list[int] | None = None,
    resume: bool = False,
    logger=None,
) -> dict[str, Any]:
    exp_cfg = config["experiment"][EXPERIMENT_KEY]
    global_cfg = config["experiment"]["global"]
    model_cfg = config["model"]

    seeds = list(seed_override) if seed_override else list(global_cfg["seeds"])
    out = ensure_dir(Path(output_dir))
    models_dir = ensure_dir(out / "models")

    data_path = Path(data_dir) / "defi_transactions.csv"
    if not data_path.is_file():
        raise FileNotFoundError(f"defi_transactions.csv not found: {data_path}")

    df = read_csv(data_path, parse_dates=["transaction_timestamp"])

    # ---- feature matrix and rule baseline ----------------------------
    X = engineered_features(df)
    y_raw = df["financial_risk_label"].astype("Float64").astype(float)
    mask = y_raw.notna().to_numpy()
    if not mask.all():
        X = X.loc[mask].reset_index(drop=True)
        y_raw = y_raw.loc[mask].reset_index(drop=True)
        df = df.loc[mask].reset_index(drop=True)
    y = y_raw.astype(int).reset_index(drop=True)
    rule_score = rule_based_risk_score(df).to_numpy()
    y_anom = df["transaction_anomaly"].astype("Float64").astype(float).fillna(0.0).astype(int).to_numpy()

    if logger:
        logger.info(
            "E5 dataset: n=%d, features=%d, financial_risk positive_rate=%.3f, "
            "transaction_anomaly rate=%.3f",
            len(X), X.shape[1], float(y.mean()), float(y_anom.mean()),
        )

    numeric_cols, categorical_cols = split_columns_by_type(X, list(X.columns))
    if categorical_cols:
        # engineered_features returns fully numeric columns by contract.
        raise RuntimeError(
            f"E5 expected all-numeric features from risk_engine; got categorical: "
            f"{categorical_cols}"
        )

    groups = df["university_id"].astype(str).to_numpy() if "university_id" in df.columns else None
    models = list(exp_cfg["models"])
    splits = list(exp_cfg["splits"])
    save_models = bool(global_cfg.get("save_fitted_models", False))
    positive_rate = float(y.mean())

    fold_rows: list[dict[str, Any]] = []
    detector_rows: list[dict[str, Any]] = []
    calib_rows: list[dict[str, Any]] = []
    models_saved = 0

    # Load anomaly detector names from config (E5 uses the same block as E3).
    anomaly_cfg = config["experiment"].get("experiment_03_blockchain", {})
    anomaly_model_names = list(anomaly_cfg.get("models", []))
    contamination = float(model_cfg.get("anomaly", {}).get("isolation_forest", {}).get(
        "params", {}
    ).get("contamination", 0.05))

    for split_name in splits:
        split_cfg = model_cfg["cross_validation"].get(split_name)
        if split_cfg is None:
            continue

        for seed in seeds:
            seed_for_models = child_seed(int(seed), f"E5.model.{split_name}")
            try:
                folds = _iter_splits(split_cfg, X, y, groups)
            except Exception as exc:
                if logger:
                    logger.error("Split '%s' failed: %s", split_name, exc)
                continue

            for fold_idx, (train_idx, test_idx) in enumerate(folds):
                X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
                y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
                y_anom_test = y_anom[test_idx]
                rule_test = rule_score[test_idx]

                # ---- rule-based baseline -----------------------------
                try:
                    rule_metrics = _evaluate_rule_baseline(rule_test, y_test.to_numpy(), positive_rate)
                    row = {
                        "experiment": EXPERIMENT_ID, "split": split_name,
                        "seed": int(seed), "fold": int(fold_idx),
                        "model": "rule_based_baseline",
                        "n_train": int(len(X_train)), "n_test": int(len(X_test)),
                    }
                    for k_, v in rule_metrics.items():
                        if k_ == "degenerate_reason":
                            row["degenerate_reason"] = v
                        else:
                            row[k_] = v
                    fold_rows.append(row)
                except Exception as exc:
                    if logger:
                        logger.warning("Rule baseline failed: %s", exc)

                # ---- supervised classifiers -------------------------
                for model_name in models:
                    try:
                        estimator = build_classifier(model_name, model_cfg, random_state=seed_for_models)
                    except Exception as exc:
                        if logger:
                            logger.warning("Build '%s' failed: %s", model_name, exc)
                        continue

                    preproc = build_preprocessing_pipeline(
                        numeric_columns=numeric_cols,
                        categorical_columns=categorical_cols,
                    )
                    pipe = Pipeline([("preprocessing", preproc), ("model", estimator)])
                    try:
                        pipe.fit(X_train, y_train)
                        y_prob = _proba(pipe, X_test)
                        y_pred = np.asarray(pipe.predict(X_test)).astype(int)
                    except Exception as exc:
                        if logger:
                            logger.error(
                                "Fit/predict %s/%s/seed=%s/fold=%d: %s",
                                split_name, model_name, seed, fold_idx, exc,
                            )
                            logger.debug(traceback.format_exc())
                        continue

                    clf = classification_metrics(y_test.to_numpy(), y_pred, y_prob)
                    row = {
                        "experiment": EXPERIMENT_ID, "split": split_name,
                        "seed": int(seed), "fold": int(fold_idx), "model": model_name,
                        "n_train": int(len(X_train)), "n_test": int(len(X_test)),
                    }
                    for k_, v in clf.items():
                        if k_ == "degenerate_reason":
                            row["degenerate_reason"] = v
                        else:
                            row[k_] = v
                    fold_rows.append(row)

                    # Calibration for the best-classifier figures.
                    try:
                        calib = calibration_table(y_test.to_numpy(), y_prob, n_bins=10)
                        calib["split"] = split_name
                        calib["seed"] = int(seed)
                        calib["fold"] = int(fold_idx)
                        calib["model"] = model_name
                        calib_rows.append(calib)
                    except Exception:
                        pass

                    if save_models and fold_idx == len(folds) - 1:
                        try:
                            save_model(
                                pipe,
                                models_dir / f"{model_name}__{split_name}__seed{seed}.joblib",
                            )
                            models_saved += 1
                        except Exception as exc:
                            if logger:
                                logger.warning("Save failed: %s", exc)

                # ---- anomaly detectors (target: transaction_anomaly) --
                if anomaly_model_names:
                    preproc = build_preprocessing_pipeline(
                        numeric_columns=numeric_cols,
                        categorical_columns=categorical_cols,
                    )
                    try:
                        preproc.fit(X_train)
                        X_train_arr = np.asarray(preproc.transform(X_train), dtype=float)
                        X_test_arr = np.asarray(preproc.transform(X_test), dtype=float)
                    except Exception as exc:
                        if logger:
                            logger.warning("Detector preproc failed: %s", exc)
                        continue
                    for det_name in anomaly_model_names:
                        try:
                            detector = build_anomaly_model(det_name, model_cfg, random_state=seed_for_models)
                            det_m = _evaluate_detector_for_anomaly(
                                detector, X_train_arr, X_test_arr, y_anom_test, contamination,
                            )
                        except Exception as exc:
                            if logger:
                                logger.warning("Detector %s failed: %s", det_name, exc)
                            continue
                        det_row = {
                            "experiment": EXPERIMENT_ID, "split": split_name,
                            "seed": int(seed), "fold": int(fold_idx), "model": det_name,
                        }
                        for k_, v in det_m.items():
                            det_row[k_] = v
                        detector_rows.append(det_row)

    if not fold_rows:
        raise RuntimeError("E5 produced zero fold rows.")

    fold_df = pd.DataFrame(fold_rows)
    write_csv_atomic(fold_df, out / "fold_metrics.csv")

    if calib_rows:
        write_csv_atomic(pd.concat(calib_rows, ignore_index=True), out / "calibration_table.csv")
    if detector_rows:
        write_csv_atomic(pd.DataFrame(detector_rows), out / "detector_metrics.csv")

    # ---- aggregate ---------------------------------------------------
    agg = (
        fold_df.groupby(["split", "model"], as_index=False)
        .agg(
            n_folds=("fold", "size"),
            n_seeds=("seed", "nunique"),
            accuracy_mean=("accuracy", "mean"),
            precision_mean=("precision", "mean"),
            recall_mean=("recall", "mean"),
            f1_mean=("f1", "mean"),
            f1_std=("f1", "std"),
            roc_auc_mean=("roc_auc", "mean"),
            roc_auc_std=("roc_auc", "std"),
            pr_auc_mean=("pr_auc", "mean"),
            mcc_mean=("mcc", "mean"),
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
    comparison_files: dict[str, str] = {}
    for split_name in splits:
        sub = agg[agg["split"] == split_name]
        if sub.empty:
            continue
        per_model = sub.set_index("model")[list(metric_directions)].to_dict(orient="index")
        try:
            comp = build_comparison_table(per_model, metric_directions=metric_directions)
            path = out / f"comparison_{split_name}.csv"
            write_csv_atomic(comp, path)
            comparison_files[split_name] = str(path)
        except Exception as exc:
            if logger:
                logger.error("Comparison failed '%s': %s", split_name, exc)

    meta = {
        "experiment": EXPERIMENT_ID,
        "dataset": "defi_transactions",
        "target": "financial_risk_label",
        "positive_rate": positive_rate,
        "n_rows": int(len(X)),
        "n_features": int(X.shape[1]),
        "feature_names": list(X.columns),
        "n_anomalies_audit": int(y_anom.sum()),
        "seeds": [int(s) for s in seeds],
        "splits": splits,
        "models": models,
        "n_fold_rows": int(len(fold_df)),
        "detector_rows": int(len(detector_rows)),
        "models_saved": models_saved,
        "baseline_note": (
            "rule_based_baseline is rule_based_risk_score thresholded at "
            "the (1 - positive_rate) quantile. It appears as a normal row "
            "in fold_metrics.csv and comparison_*.csv."
        ),
        "config_hash": config_hash(config),
        "data_checksum": sha256_file(data_path),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    write_json_atomic(meta, out / "run_metadata.json")

    return {
        "experiment": EXPERIMENT_ID,
        "output_dir": str(out),
        "n_fold_rows": int(len(fold_df)),
        "n_models": int(fold_df["model"].nunique()),
        "n_detector_rows": int(len(detector_rows)),
        "comparison_files": comparison_files,
        "models_saved": models_saved,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="E5 — DeFi Risk Prediction")
    parser.add_argument("--profile", default="lightweight")
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    ctx = RunContext.start(prefix=f"E5_{args.profile}", to_console=not args.quiet)
    logger = ctx.logger("E5")
    configs = load_all_configs()
    data_dir = Path(args.data_dir) if args.data_dir else resolve(f"data/synthetic/{args.profile}")
    output_dir = Path(args.output_dir) if args.output_dir else resolve(f"results/metrics/E5_{ctx.run_id}")
    logger.info("Data: %s", data_dir)
    logger.info("Output: %s", output_dir)

    try:
        result = run(
            config=configs, data_dir=data_dir, output_dir=output_dir,
            seed_override=args.seeds, resume=args.resume, logger=logger,
        )
    except Exception as exc:
        logger.error("E5 failed: %s", exc)
        logger.debug(traceback.format_exc())
        return 1
    logger.info("E5 complete: %s", result)
    return 0


if __name__ == "__main__":
    sys.exit(main())