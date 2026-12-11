"""E4 — Tokenomics Evaluation and Retention Association.

Two-dataset structure
---------------------
E4 predicts ``students.retention_status`` using features derived from
*per-student aggregates over token_transactions.csv* plus the student's own
demographic and engagement columns. Because the feature set spans two CSVs,
:func:`src.feature_engineering.feature_builder.build_feature_matrix` (which
operates on a single dataset) is not used. This module performs the join
explicitly and documents it below.

Leakage
-------
The target is ``retention_status``, the most downstream variable in the
causal chain engagement → participation → loyalty → retention. Per
:data:`src.feature_engineering.leakage_detection._POST_OUTCOME_PARENTS`,
the set of post-outcome exclusions for this target is empty: using
``token_participation``, ``loyalty_score``, and the token aggregates as
predictors is legitimate and is precisely what RQ3 tests.

Pre-flight
----------
``token_engine.reconcile()`` must pass. If the token circulation identity
does not hold, E4 aborts — it means the token data is structurally invalid
and any downstream association is meaningless.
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
from sklearn.model_selection import (
    GroupShuffleSplit,
    KFold,
    StratifiedKFold,
)
from sklearn.pipeline import Pipeline

from src.evaluation.classification_metrics import classification_metrics
from src.evaluation.model_comparison import build_comparison_table
from src.feature_engineering.preprocessing import (
    build_preprocessing_pipeline,
    split_columns_by_type,
)
from src.models import build_classifier, save_model
from src.tokenomics.loyalty_analytics import cohort_retention_association
from src.tokenomics.token_engine import reconcile
from src.utils.config_loader import config_hash, load_all_configs
from src.utils.hashing import sha256_file
from src.utils.io_utils import read_csv, write_csv_atomic, write_json_atomic
from src.utils.logging_utils import RunContext
from src.utils.paths import ensure_dir, resolve
from src.utils.seed_utils import child_seed

EXPERIMENT_ID = "E4"
EXPERIMENT_KEY = "experiment_04_tokenomics"


# ---------------------------------------------------------------------------
# Feature engineering: aggregate token transactions per student.
# ---------------------------------------------------------------------------

def _aggregate_tokens_per_student(tokens: pd.DataFrame) -> pd.DataFrame:
    """Return per-student token features indexed by student_id.

    Features:
    - ``txn_count``: total token transactions for the student.
    - ``count_<type>``: one column per transaction type (5 total).
    - ``amount_sum``, ``amount_mean``: sum and mean of token_amount.
    - ``rewards_received``: sum of amounts where transaction_type is a
      reward type (reward_allocation, referral_reward, loyalty_participation).
    - ``redemptions``: sum of amounts where transaction_type is redemption.
    - ``effectiveness_mean``, ``effectiveness_std``: reward_effectiveness.
    - ``distinct_channels``: number of distinct participation_channel values.
    - ``has_referral``: whether the student made or received a referral reward.
    """
    reward_types = {"reward_allocation", "referral_reward", "loyalty_participation"}
    grouped = tokens.groupby("student_id", sort=False)
    base = grouped.agg(
        txn_count=("token_tx_id", "size"),
        amount_sum=("token_amount", "sum"),
        amount_mean=("token_amount", "mean"),
        effectiveness_mean=("reward_effectiveness", "mean"),
        effectiveness_std=("reward_effectiveness", "std"),
        distinct_channels=("participation_channel", "nunique"),
    ).reset_index()

    type_counts = (
        tokens.assign(one=1)
        .pivot_table(
            index="student_id",
            columns="transaction_type",
            values="one",
            aggfunc="sum",
            fill_value=0,
        )
        .add_prefix("count_")
        .reset_index()
    )

    is_reward = tokens["transaction_type"].astype(str).isin(reward_types)
    is_redeem = tokens["transaction_type"].astype(str) == "redemption"
    sums = tokens.assign(
        _reward_amt=tokens["token_amount"].astype(float) * is_reward,
        _redeem_amt=tokens["token_amount"].astype(float) * is_redeem,
        _has_ref=is_reward & (tokens["transaction_type"].astype(str) == "referral_reward"),
    ).groupby("student_id", sort=False).agg(
        rewards_received=("_reward_amt", "sum"),
        redemptions=("_redeem_amt", "sum"),
        has_referral=("_has_ref", "max"),
    ).reset_index()

    out = base.merge(type_counts, on="student_id", how="left") \
              .merge(sums, on="student_id", how="left")
    out["has_referral"] = out["has_referral"].fillna(False).astype(int)
    out["effectiveness_std"] = out["effectiveness_std"].fillna(0.0)
    for col in out.columns:
        if col != "student_id" and out[col].dtype.kind in {"i", "u", "f"}:
            out[col] = out[col].fillna(0.0)
    return out


def _build_e4_features(
    tokens_path: Path, students_path: Path
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, list[str]]:
    """Return ``(X, y, joined_df, token_feature_names)``.

    - Aggregates token_transactions per student.
    - Left-joins the aggregates onto students on student_id, filling zeros
      for students with no token activity.
    - Target is students.retention_status.
    - Features are: (a) token aggregates, (b) student's engagement_score,
      token_participation, loyalty_score, study_year, website_visits,
      campaign_interactions, academic_program, admission_channel.
    - Does not include student_id, university_id, or retention_status.
    """
    tokens = read_csv(tokens_path)
    students = read_csv(students_path)

    if tokens.empty or students.empty:
        raise ValueError("token_transactions.csv or students.csv is empty.")

    agg = _aggregate_tokens_per_student(tokens)
    token_cols = [c for c in agg.columns if c != "student_id"]

    joined = students.merge(agg, on="student_id", how="left")
    for c in token_cols:
        if joined[c].dtype.kind in {"i", "u", "f"}:
            joined[c] = joined[c].fillna(0.0)

    # Target
    y_raw = joined["retention_status"].astype("Float64").astype(float)
    mask = y_raw.notna().to_numpy()
    joined = joined.loc[mask].reset_index(drop=True)
    y = y_raw.loc[mask].astype(int).reset_index(drop=True)

    student_feature_cols = [
        "engagement_score",
        "token_participation",
        "loyalty_score",
        "study_year",
        "website_visits",
        "campaign_interactions",
        "academic_program",
        "admission_channel",
    ]
    missing = [c for c in student_feature_cols if c not in joined.columns]
    if missing:
        raise KeyError(f"students.csv missing columns: {missing}.")

    feature_names = token_cols + student_feature_cols
    X = joined[feature_names].copy()

    # Cast nullable student columns.
    for c in ("study_year", "website_visits", "campaign_interactions"):
        X[c] = X[c].astype("Float64").astype("float64")
    for c in ("engagement_score", "token_participation", "loyalty_score"):
        X[c] = X[c].astype("Float64").astype("float64")
    for c in ("academic_program", "admission_channel"):
        X[c] = X[c].astype("object")

    # Manual leakage sanity check: none of the feature names should be the
    # target, an identifier, or audit.
    forbidden = {"retention_status", "student_id", "university_id"}
    overlap = forbidden & set(feature_names)
    if overlap:
        raise RuntimeError(
            f"E4 feature set contains forbidden columns: {sorted(overlap)}."
        )

    return X, y, joined, token_cols


# ---------------------------------------------------------------------------
# CV helper
# ---------------------------------------------------------------------------

def _iter_splits(
    split_cfg: dict[str, Any],
    X: pd.DataFrame,
    y: pd.Series,
    groups: np.ndarray | None,
) -> list[tuple[np.ndarray, np.ndarray]]:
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
            n_splits=1,
            test_size=float(split_cfg.get("holdout_fraction", 0.20)),
            random_state=0,
        )
        return list(splitter.split(X, y, groups))
    raise ValueError(f"E4 does not support split strategy '{strategy}'.")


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

    tokens_path = Path(data_dir) / "token_transactions.csv"
    students_path = Path(data_dir) / "students.csv"
    if not tokens_path.is_file() or not students_path.is_file():
        raise FileNotFoundError(
            f"E4 requires token_transactions.csv and students.csv under {data_dir}."
        )

    # ---- pre-flight: reconciliation ----------------------------------
    rec = reconcile(tokens_path)
    if logger:
        logger.info("Reconciliation: passed=%s, error=%.6f", rec.passed, rec.absolute_error)
    if not rec.passed:
        raise RuntimeError(
            f"E4 pre-flight: token circulation does not reconcile "
            f"(error={rec.absolute_error:.6f}, tolerance={rec.tolerance}). "
            f"Fix the token generator before running E4."
        )

    # ---- build features ---------------------------------------------
    X, y, joined, token_cols = _build_e4_features(tokens_path, students_path)
    if logger:
        logger.info(
            "E4 dataset: n=%d, features=%d (%d token-derived), positive_rate=%.3f",
            len(X), X.shape[1], len(token_cols), float(y.mean()),
        )

    # ---- association test (descriptive) ------------------------------
    assoc = cohort_retention_association(tokens_path, students_path)
    write_json_atomic(
        {"experiment": EXPERIMENT_ID, "association": assoc.as_dict()},
        out / "retention_association.json",
    )
    if logger:
        logger.info(
            "Chi-square=%.3f, p=%.4g; Spearman rho=%.4f, p=%.4g",
            assoc.chi2_stat, assoc.chi2_pvalue, assoc.spearman_rho, assoc.spearman_pvalue,
        )

    # ---- groups for generalization split ----------------------------
    groups = (
        joined["university_id"].astype(str).to_numpy()
        if "university_id" in joined.columns else None
    )

    numeric_cols, categorical_cols = split_columns_by_type(X, list(X.columns))
    models = list(exp_cfg["models"])
    splits = list(exp_cfg["splits"])
    save_models = bool(global_cfg.get("save_fitted_models", False))

    fold_rows: list[dict[str, Any]] = []
    models_saved = 0

    for split_name in splits:
        split_cfg = model_cfg["cross_validation"].get(split_name)
        if split_cfg is None:
            continue

        for seed in seeds:
            seed_for_models = child_seed(int(seed), f"E4.model.{split_name}")
            try:
                folds = _iter_splits(split_cfg, X, y, groups)
            except Exception as exc:
                if logger:
                    logger.error("Split '%s' failed: %s", split_name, exc)
                continue

            for fold_idx, (train_idx, test_idx) in enumerate(folds):
                X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
                y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

                for model_name in models:
                    try:
                        estimator = build_classifier(
                            model_name, model_cfg, random_state=seed_for_models
                        )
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
                        if hasattr(pipe, "predict_proba"):
                            y_prob = np.asarray(pipe.predict_proba(X_test))[:, 1]
                        elif hasattr(pipe, "decision_function"):
                            s = np.asarray(pipe.decision_function(X_test))
                            ranks = pd.Series(s).rank(method="average")
                            y_prob = (ranks / (len(ranks) + 1)).to_numpy()
                        else:
                            y_prob = None
                        y_pred = np.asarray(pipe.predict(X_test)).astype(int)
                    except Exception as exc:
                        if logger:
                            logger.error(
                                "Fit/predict failed %s/%s/seed=%s/fold=%d: %s",
                                split_name, model_name, seed, fold_idx, exc,
                            )
                            logger.debug(traceback.format_exc())
                        continue

                    clf = classification_metrics(y_test.to_numpy(), y_pred, y_prob)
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
                    for k_, v in clf.items():
                        if k_ == "degenerate_reason":
                            row["degenerate_reason"] = v
                        else:
                            row[k_] = v
                    fold_rows.append(row)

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

    if not fold_rows:
        raise RuntimeError("E4 produced zero fold rows.")

    fold_df = pd.DataFrame(fold_rows)
    write_csv_atomic(fold_df, out / "fold_metrics.csv")

    agg = (
        fold_df.groupby(["split", "model"], as_index=False)
        .agg(
            n_folds=("fold", "size"),
            n_seeds=("seed", "nunique"),
            accuracy_mean=("accuracy", "mean"),
            f1_mean=("f1", "mean"),
            f1_std=("f1", "std"),
            mcc_mean=("mcc", "mean"),
            roc_auc_mean=("roc_auc", "mean"),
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
        "target": "retention_status",
        "linked_datasets": ["token_transactions", "students"],
        "n_rows": int(len(X)),
        "n_token_features": len(token_cols),
        "token_feature_names": token_cols,
        "n_student_features": X.shape[1] - len(token_cols),
        "positive_rate": float(y.mean()),
        "seeds": [int(s) for s in seeds],
        "splits": splits,
        "models": models,
        "n_fold_rows": int(len(fold_df)),
        "models_saved": models_saved,
        "reconciliation": rec.as_dict(),
        "association": assoc.as_dict(),
        "leakage_note": (
            "Target retention_status has empty post-outcome exclusions by "
            "schema design (see _POST_OUTCOME_PARENTS). token_participation "
            "and loyalty_score are legitimate predictors for this target; "
            "that is what RQ3 tests."
        ),
        "config_hash": config_hash(config),
        "tokens_checksum": sha256_file(tokens_path),
        "students_checksum": sha256_file(students_path),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    write_json_atomic(meta, out / "run_metadata.json")

    return {
        "experiment": EXPERIMENT_ID,
        "output_dir": str(out),
        "n_fold_rows": int(len(fold_df)),
        "n_models": int(fold_df["model"].nunique()),
        "association": assoc.as_dict(),
        "comparison_files": comparison_files,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="E4 — Tokenomics and Retention")
    parser.add_argument("--profile", default="lightweight")
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    ctx = RunContext.start(prefix=f"E4_{args.profile}", to_console=not args.quiet)
    logger = ctx.logger("E4")
    configs = load_all_configs()
    data_dir = Path(args.data_dir) if args.data_dir else resolve(f"data/synthetic/{args.profile}")
    output_dir = Path(args.output_dir) if args.output_dir else resolve(f"results/metrics/E4_{ctx.run_id}")
    logger.info("Data: %s", data_dir)
    logger.info("Output: %s", output_dir)

    try:
        result = run(
            config=configs, data_dir=data_dir, output_dir=output_dir,
            seed_override=args.seeds, resume=args.resume, logger=logger,
        )
    except Exception as exc:
        logger.error("E4 failed: %s", exc)
        logger.debug(traceback.format_exc())
        return 1
    logger.info("E4 complete: %s", result)
    return 0


if __name__ == "__main__":
    sys.exit(main())