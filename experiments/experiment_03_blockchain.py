"""E3 — Blockchain Transaction Anomaly Detection.

Pre-flight
----------
The ledger is validated via :class:`src.blockchain.ledger_validator.LedgerValidator`
before any model is trained. If the ledger has hard failures (unexpected
chain breaks, contract-type mismatches, anomaly-label inconsistencies), E3
aborts with a clear error. This is a hard requirement: detecting anomalies
in a chain that is itself invalid is meaningless.

Features (self-contained, not from build_feature_matrix)
--------------------------------------------------------
- ``log_amount`` = log1p(transaction_amount)
- ``fee_ratio``  = transaction_fee / (transaction_amount + 1)
- ``seconds_since_prev_same_wallet`` (0 if first in wallet)
- ``block_number``
- one-hot of ``transaction_type`` (6 types)
- one-hot of ``smart_contract_id`` (7 contracts)
- one-hot of ``transaction_status`` (3 statuses)

These are computed on the whole dataset. None of them uses the target
``is_anomaly`` or the audit ``anomaly_type`` column.

Known limitation
----------------
``duplicate_hash`` anomalies have feature values indistinguishable from
normal transactions; they are detectable only via hash-chain recomputation,
which is a structural check, not a machine-learning one. E3 therefore
reports that the models cannot detect this subtype from features alone. This
is a documented result, not a failure.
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

from src.blockchain.blockchain import Blockchain, BlockchainError
from src.blockchain.ledger_validator import LedgerValidator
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

EXPERIMENT_ID = "E3"
EXPERIMENT_KEY = "experiment_03_blockchain"


# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------

def _blockchain_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return the engineered blockchain feature matrix.

    Requires columns: transaction_amount, transaction_fee,
    transaction_timestamp, block_number, transaction_type,
    smart_contract_id, transaction_status, wallet_id.

    Does not read is_anomaly or anomaly_type.
    """
    required = {
        "transaction_amount", "transaction_fee", "transaction_timestamp",
        "block_number", "transaction_type", "smart_contract_id",
        "transaction_status", "wallet_id",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"blockchain features: missing columns {sorted(missing)}.")

    out = pd.DataFrame(index=df.index)
    out["log_amount"] = np.log1p(df["transaction_amount"].astype(float).clip(lower=0))
    out["fee_ratio"] = df["transaction_fee"].astype(float) / (
        df["transaction_amount"].astype(float) + 1.0
    )
    out["fee_ratio"] = out["fee_ratio"].clip(lower=0, upper=1e3)
    out["block_number"] = df["block_number"].astype(float)

    # Seconds since previous transaction in the same wallet.
    ts = pd.to_datetime(df["transaction_timestamp"])
    tmp = pd.DataFrame(
        {"wallet_id": df["wallet_id"].astype(str), "ts": ts}
    ).sort_values(["wallet_id", "ts"]).reset_index()
    tmp["seconds_since_prev"] = tmp.groupby("wallet_id")["ts"].diff().dt.total_seconds()
    tmp["seconds_since_prev"] = tmp["seconds_since_prev"].fillna(0.0).clip(lower=0)
    seconds = tmp.set_index("index")["seconds_since_prev"].reindex(df.index)
    out["seconds_since_prev_same_wallet"] = seconds.astype(float).fillna(0.0).to_numpy()

    out["transaction_type"] = df["transaction_type"].astype(str)
    out["smart_contract_id"] = df["smart_contract_id"].astype(str)
    out["transaction_status"] = df["transaction_status"].astype(str)
    return out


# ---------------------------------------------------------------------------
# CV helper
# ---------------------------------------------------------------------------

def _iter_splits(
    split_cfg: dict[str, Any], X: pd.DataFrame, y: pd.Series
) -> list[tuple[np.ndarray, np.ndarray]]:
    strategy = str(split_cfg["strategy"])
    n_splits = int(split_cfg.get("n_splits", 5))
    shuffle = bool(split_cfg.get("shuffle", True))

    if strategy == "stratified_kfold":
        if int(y.nunique()) >= n_splits:
            splitter = StratifiedKFold(n_splits=n_splits, shuffle=shuffle, random_state=0)
            return list(splitter.split(X, y))
        splitter = KFold(n_splits=n_splits, shuffle=shuffle, random_state=0)
        return list(splitter.split(X))
    raise ValueError(f"E3 does not support split strategy '{strategy}'.")


# ---------------------------------------------------------------------------
# Detector evaluation
# ---------------------------------------------------------------------------

def _evaluate_detector(
    *,
    detector: Any,
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    contamination: float,
) -> dict[str, Any]:
    """Fit ``detector`` on X_train, threshold via train quantile, score X_test.

    Returns a dict of anomaly metrics + classification metrics at the
    same threshold.
    """
    detector.fit(X_train)
    train_scores = np.asarray(detector.decision_function(X_train), dtype=float).reshape(-1)
    test_scores = np.asarray(detector.decision_function(X_test), dtype=float).reshape(-1)

    threshold = float(np.quantile(train_scores, 1.0 - contamination))
    y_pred = (test_scores > threshold).astype(int)

    n = len(test_scores)
    k = max(1, int(round(contamination * n)))
    k = min(k, n)

    metrics: dict[str, Any] = {
        "threshold": threshold,
        "n_test": n,
        "n_test_positive": int(y_test.sum()),
    }
    metrics.update(
        anomaly_metrics_at_threshold(test_scores, y_test, threshold=threshold)
    )
    metrics["precision_at_k"] = precision_at_k(test_scores, y_test, k)
    metrics["recall_at_k"] = recall_at_k(test_scores, y_test, k)
    metrics["k"] = k
    return metrics


# ---------------------------------------------------------------------------
# Main run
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
    exp_cfg = config["experiment"][EXPERIMENT_KEY]
    global_cfg = config["experiment"]["global"]
    model_cfg = config["model"]

    seeds = list(seed_override) if seed_override else list(global_cfg["seeds"])
    out = ensure_dir(Path(output_dir))
    models_dir = ensure_dir(out / "models")

    data_path = Path(data_dir) / "blockchain_transactions.csv"
    if not data_path.is_file():
        raise FileNotFoundError(f"blockchain_transactions.csv not found: {data_path}")

    # ---- pre-flight: ledger validation --------------------------------
    if logger:
        logger.info("Validating ledger before fitting any model...")
    try:
        validator = LedgerValidator.from_csv(data_path)
    except BlockchainError as exc:
        raise RuntimeError(f"E3 pre-flight: could not load ledger: {exc}") from exc
    report = validator.validate()
    if not report.passed:
        raise RuntimeError(
            f"E3 pre-flight: ledger validation FAILED. "
            f"chain_passed={report.chain_passed}, "
            f"unexpected_breaks={report.chain_unexpected_breaks}, "
            f"issues={len(report.issues)}. Fix the ledger before running E3."
        )
    if logger:
        logger.info(
            "Ledger OK: %d blocks, %d transactions, %d expected duplicate-hash breaks.",
            report.n_blocks, report.n_transactions, report.chain_expected_breaks,
        )

    # ---- load and engineer features -----------------------------------
    df = read_csv(data_path, parse_dates=["transaction_timestamp"])
    y = df["is_anomaly"].astype("Float64").astype(float).fillna(0.0).astype(int)
    features_df = _blockchain_features(df)
    if logger:
        logger.info(
            "E3 dataset: n=%d, anomalies=%d (%.3f%%)",
            len(df), int(y.sum()), 100.0 * float(y.mean()),
        )

    X = features_df.reset_index(drop=True)
    y = y.reset_index(drop=True)
    df = df.reset_index(drop=True)

    numeric_cols, categorical_cols = split_columns_by_type(X, list(X.columns))

    # ---- models and splits --------------------------------------------
    anomaly_models = [m for m in exp_cfg.get("models", [])]
    supervised_models = [m for m in exp_cfg.get("supervised_comparison", [])]
    splits = list(exp_cfg["splits"])
    save_models = bool(global_cfg.get("save_fitted_models", False))

    contamination = float(model_cfg.get("anomaly", {}).get(
        "isolation_forest", {}
    ).get("params", {}).get("contamination", 0.02))

    fold_rows: list[dict[str, Any]] = []
    models_saved = 0

    for split_name in splits:
        split_cfg = model_cfg["cross_validation"].get(split_name)
        if split_cfg is None:
            raise KeyError(f"model_config.cross_validation has no '{split_name}'.")

        for seed in seeds:
            seed_for_models = child_seed(int(seed), f"E3.model.{split_name}")
            try:
                folds = _iter_splits(split_cfg, X, y)
            except Exception as exc:
                if logger:
                    logger.error("Split '%s' failed: %s", split_name, exc)
                continue

            for fold_idx, (train_idx, test_idx) in enumerate(folds):
                X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
                y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

                preproc = build_preprocessing_pipeline(
                    numeric_columns=numeric_cols,
                    categorical_columns=categorical_cols,
                )
                preproc.fit(X_train)
                X_train_arr = preproc.transform(X_train)
                X_test_arr = preproc.transform(X_test)
                X_train_arr = np.asarray(X_train_arr, dtype=float)
                X_test_arr = np.asarray(X_test_arr, dtype=float)

                # ---- unsupervised detectors ---------------------------
                for model_name in anomaly_models:
                    try:
                        detector = build_anomaly_model(
                            model_name, model_cfg, random_state=seed_for_models
                        )
                    except Exception as exc:
                        if logger:
                            logger.warning(
                                "Could not build detector '%s': %s", model_name, exc
                            )
                        continue

                    try:
                        det_metrics = _evaluate_detector(
                            detector=detector,
                            X_train=X_train_arr,
                            X_test=X_test_arr,
                            y_test=y_test.to_numpy(),
                            contamination=contamination,
                        )
                    except Exception as exc:
                        if logger:
                            logger.error(
                                "Detector %s failed fold %d: %s",
                                model_name, fold_idx, exc,
                            )
                            logger.debug(traceback.format_exc())
                        continue

                    row: dict[str, Any] = {
                        "experiment": EXPERIMENT_ID,
                        "split": split_name,
                        "seed": int(seed),
                        "fold": int(fold_idx),
                        "model": model_name,
                        "kind": "unsupervised",
                        "n_train": int(len(X_train)),
                        "n_test": int(len(X_test)),
                    }
                    for k, v in det_metrics.items():
                        row[f"anom_{k}"] = v
                    fold_rows.append(row)

                # ---- supervised baselines ----------------------------
                for model_name in supervised_models:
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
                    try:
                        estimator.fit(X_train_arr, y_train)
                        if hasattr(estimator, "predict_proba"):
                            y_prob = np.asarray(estimator.predict_proba(X_test_arr))[:, 1]
                        else:
                            scores = np.asarray(estimator.decision_function(X_test_arr))
                            ranks = pd.Series(scores).rank(method="average")
                            y_prob = (ranks / (len(ranks) + 1)).to_numpy()
                        y_pred = np.asarray(estimator.predict(X_test_arr)).astype(int)
                    except Exception as exc:
                        if logger:
                            logger.error(
                                "Classifier %s failed fold %d: %s",
                                model_name, fold_idx, exc,
                            )
                        continue

                    clf = classification_metrics(y_test.to_numpy(), y_pred, y_prob)
                    # Also anomaly-appropriate metrics.
                    anom = anomaly_metrics_at_threshold(y_prob, y_test.to_numpy(), threshold=0.5)
                    k = max(1, int(round(contamination * len(y_test))))
                    k = min(k, len(y_test))
                    anom["precision_at_k"] = precision_at_k(y_prob, y_test.to_numpy(), k)
                    anom["recall_at_k"] = recall_at_k(y_prob, y_test.to_numpy(), k)
                    anom["k"] = k

                    row = {
                        "experiment": EXPERIMENT_ID,
                        "split": split_name,
                        "seed": int(seed),
                        "fold": int(fold_idx),
                        "model": model_name,
                        "kind": "supervised",
                        "n_train": int(len(X_train)),
                        "n_test": int(len(X_test)),
                    }
                    for k_, v in clf.items():
                        if k_ == "degenerate_reason":
                            row["degenerate_reason"] = v
                        else:
                            row[k_] = v
                    for k_, v in anom.items():
                        row[f"anom_{k_}"] = v
                    fold_rows.append(row)

                    if save_models and fold_idx == len(folds) - 1:
                        try:
                            save_model(
                                estimator,
                                models_dir / f"{model_name}__{split_name}__seed{seed}.joblib",
                            )
                            models_saved += 1
                        except Exception as exc:
                            if logger:
                                logger.warning("Could not save model: %s", exc)

    if not fold_rows:
        raise RuntimeError("E3 produced zero fold rows. Check logs.")

    fold_df = pd.DataFrame(fold_rows)
    write_csv_atomic(fold_df, out / "fold_metrics.csv")

    # ---- aggregate ----------------------------------------------------
    agg_cols = {
        "n_folds": ("fold", "size"),
        "n_seeds": ("seed", "nunique"),
        "pr_auc_mean": ("anom_pr_auc", "mean"),
        "precision_at_k_mean": ("anom_precision_at_k", "mean"),
        "recall_at_k_mean": ("anom_recall_at_k", "mean"),
        "anom_f1_mean": ("anom_f1", "mean"),
    }
    # supervised-only aggregate columns
    if "roc_auc" in fold_df.columns:
        agg_cols["roc_auc_mean"] = ("roc_auc", "mean")
        agg_cols["f1_mean"] = ("f1", "mean")
        agg_cols["mcc_mean"] = ("mcc", "mean")

    agg = fold_df.groupby(["split", "kind", "model"], as_index=False).agg(
        **{name: stat for name, stat in agg_cols.items()}
    )
    write_csv_atomic(agg, out / "aggregate_metrics.csv")

    # ---- comparison table (detectors + supervised, on PR-AUC) --------
    metric_directions = {
        "pr_auc_mean": "higher",
        "precision_at_k_mean": "higher",
        "recall_at_k_mean": "higher",
        "anom_f1_mean": "higher",
    }
    comparison_files: dict[str, str] = {}
    for split_name in splits:
        sub = agg[agg["split"] == split_name]
        if sub.empty:
            continue
        per_model = {
            row["model"]: {m: float(row[m]) if pd.notna(row[m]) else float("nan")
                           for m in metric_directions}
            for _, row in sub.iterrows()
        }
        try:
            comp = build_comparison_table(per_model, metric_directions=metric_directions)
            path = out / f"comparison_{split_name}.csv"
            write_csv_atomic(comp, path)
            comparison_files[split_name] = str(path)
        except Exception as exc:
            if logger:
                logger.error("Comparison build failed for '%s': %s", split_name, exc)

    # ---- metadata -----------------------------------------------------
    meta = {
        "experiment": EXPERIMENT_ID,
        "dataset": "blockchain_transactions",
        "target": "is_anomaly",
        "anomaly_rate": float(y.mean()),
        "seeds": [int(s) for s in seeds],
        "splits": splits,
        "anomaly_models": anomaly_models,
        "supervised_models": supervised_models,
        "contamination": contamination,
        "n_rows": int(len(df)),
        "n_anomalies": int(y.sum()),
        "n_anomaly_types": {
            str(k): int(v)
            for k, v in df["anomaly_type"].astype(str).value_counts().items()
            if k != "nan"
        },
        "ledger_preflight": report.as_dict(),
        "limitations": (
            "duplicate_hash anomalies are indistinguishable from normal "
            "transactions by their feature values; they are detected only "
            "structurally, by hash recomputation, not by ML. E3's per-subtype "
            "recall against duplicate_hash is expected to be near zero. This "
            "is a documented result, not a failure of the models."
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
        "comparison_files": comparison_files,
        "models_saved": models_saved,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="E3 — Blockchain Anomaly Detection")
    parser.add_argument("--profile", default="lightweight")
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    ctx = RunContext.start(prefix=f"E3_{args.profile}", to_console=not args.quiet)
    logger = ctx.logger("E3")
    configs = load_all_configs()
    data_dir = (Path(args.data_dir) if args.data_dir else resolve(f"data/synthetic/{args.profile}"))
    output_dir = (Path(args.output_dir) if args.output_dir else resolve(f"results/metrics/E3_{ctx.run_id}"))
    logger.info("Data: %s", data_dir)
    logger.info("Output: %s", output_dir)

    try:
        result = run(
            config=configs, data_dir=data_dir, output_dir=output_dir,
            seed_override=args.seeds, resume=args.resume, logger=logger,
        )
    except Exception as exc:
        logger.error("E3 failed: %s", exc)
        logger.debug(traceback.format_exc())
        return 1
    logger.info("E3 complete: %s", result)
    return 0


if __name__ == "__main__":
    sys.exit(main())