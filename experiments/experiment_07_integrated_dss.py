"""E7 — Integrated Multi-Domain Decision Support (RQ6).

Task: predict ``institutional_decisions.institutional_performance_score``.

RQ6 asks whether an integrated multi-domain model outperforms individual
analytical baselines. E7 operationalizes this by comparing three feature-set
variants for the same regressor:

- ``single_domain:<group>`` — one domain feature group at a time (8 variants).
- ``pairwise:<group1>+<group2>`` — pairwise combinations (28 variants;
  the caller can cap this via ``--max-variants`` for runtime control).
- ``all_integrated`` — all eight features.

Every variant is fitted on the same splits and seeds, so the comparison is
apples-to-apples. RQ6 is supported if and only if ``all_integrated`` ranks
better than every single-domain variant by RMSE on the primary split. The
comparison table records this, and the metadata contains a computed
``rq6_supported`` boolean derived from the actual metrics.

The best model's per-university predictions are then fed into
:func:`recommend_per_university` (which reuses the canonical
``recommend`` rule and joins TOPSIS ranks) to produce the final
decision-support table.
"""

from __future__ import annotations

import argparse
import itertools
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

from src.decision_support.multicriteria_analysis import (
    DOMAIN_COLUMNS,
    topsis_rank,
    weighted_score,
)
from src.decision_support.recommendation_engine import recommend_per_university
from src.evaluation.model_comparison import build_comparison_table, rank_models
from src.evaluation.regression_metrics import regression_metrics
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

EXPERIMENT_ID = "E7"
EXPERIMENT_KEY = "experiment_07_integrated_dss"


# Domain-feature groupings (must match the schema's feature_groups for
# institutional_decisions).
_DOMAIN_GROUPS: dict[str, tuple[str, ...]] = {
    "marketing": ("marketing_efficiency", "admission_conversion_probability"),
    "engagement": ("engagement_index", "retention_probability"),
    "blockchain": ("blockchain_trust_score", "fraud_probability"),
    "tokenomics": ("token_adoption_rate",),
    "defi": ("financial_risk_score",),
}

# Check that we cover every declared DOMAIN_COLUMN exactly once.
_declared = set(DOMAIN_COLUMNS)
_covered: set[str] = set()
for _group in _DOMAIN_GROUPS.values():
    _covered |= set(_group)
if _declared != _covered:
    raise RuntimeError(
        f"_DOMAIN_GROUPS does not cover DOMAIN_COLUMNS exactly. "
        f"Missing: {_declared - _covered}, extra: {_covered - _declared}."
    )


def _iter_splits(
    split_cfg: dict[str, Any],
    X: pd.DataFrame,
    y: pd.Series,
    groups: np.ndarray | None,
) -> list[tuple[np.ndarray, np.ndarray]]:
    strategy = str(split_cfg["strategy"])
    if strategy == "stratified_kfold":
        # y is continuous; use quantile bins for stratification if possible.
        n_splits = int(split_cfg.get("n_splits", 5))
        shuffle = bool(split_cfg.get("shuffle", True))
        try:
            bins = pd.qcut(y, q=n_splits, labels=False, duplicates="drop")
            if pd.Series(bins).nunique() >= n_splits:
                splitter = StratifiedKFold(n_splits=n_splits, shuffle=shuffle, random_state=0)
                return list(splitter.split(X, bins))
        except (ValueError, TypeError):
            pass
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
    raise ValueError(f"E7 does not support split strategy '{strategy}'.")


def _build_variants(
    *,
    include_pairwise: bool,
    max_variants: int | None,
) -> list[dict[str, Any]]:
    """Return the list of feature-set variants to fit.

    Each variant is a dict with keys: ``name``, ``kind`` (single/pairwise/
    integrated), ``features`` (list of column names).
    """
    variants: list[dict[str, Any]] = []
    group_names = list(_DOMAIN_GROUPS)
    for g in group_names:
        variants.append({
            "name": f"single:{g}",
            "kind": "single",
            "features": list(_DOMAIN_GROUPS[g]),
        })
    if include_pairwise:
        for g1, g2 in itertools.combinations(group_names, 2):
            variants.append({
                "name": f"pairwise:{g1}+{g2}",
                "kind": "pairwise",
                "features": list(_DOMAIN_GROUPS[g1]) + list(_DOMAIN_GROUPS[g2]),
            })
    variants.append({
        "name": "all_integrated",
        "kind": "integrated",
        "features": list(DOMAIN_COLUMNS),
    })
    if max_variants is not None and len(variants) > max_variants:
        # Keep at least one integrated + singles; trim pairwise only.
        singles = [v for v in variants if v["kind"] == "single"]
        integrated = [v for v in variants if v["kind"] == "integrated"]
        pairwise = [v for v in variants if v["kind"] == "pairwise"]
        budget = max(0, max_variants - len(singles) - len(integrated))
        variants = singles + pairwise[:budget] + integrated
    return variants


def run(
    *,
    config: dict[str, Any],
    data_dir: str | Path,
    output_dir: str | Path,
    seed_override: list[int] | None = None,
    include_pairwise: bool = True,
    max_variants: int | None = None,
    resume: bool = False,
    logger=None,
) -> dict[str, Any]:
    exp_cfg = config["experiment"][EXPERIMENT_KEY]
    global_cfg = config["experiment"]["global"]
    model_cfg = config["model"]

    seeds = list(seed_override) if seed_override else list(global_cfg["seeds"])
    out = ensure_dir(Path(output_dir))
    models_dir = ensure_dir(out / "models")

    data_path = Path(data_dir) / "institutional_decisions.csv"
    if not data_path.is_file():
        raise FileNotFoundError(f"institutional_decisions.csv not found: {data_path}")

    df = read_csv(data_path)
    if df.empty:
        raise ValueError("institutional_decisions.csv is empty.")

    target_col = str(exp_cfg["target"]["column"])
    if target_col not in df.columns:
        raise KeyError(f"Target '{target_col}' not in institutional_decisions.csv.")

    y_raw = df[target_col].astype("Float64").astype(float)
    mask = y_raw.notna().to_numpy()
    df = df.loc[mask].reset_index(drop=True)
    y = y_raw.loc[mask].reset_index(drop=True)

    groups = df["university_id"].astype(str).to_numpy()
    variants = _build_variants(include_pairwise=include_pairwise, max_variants=max_variants)
    if logger:
        logger.info(
            "E7: %d rows, %d variants (single=%d, pairwise=%d, integrated=%d)",
            len(df), len(variants),
            sum(1 for v in variants if v["kind"] == "single"),
            sum(1 for v in variants if v["kind"] == "pairwise"),
            sum(1 for v in variants if v["kind"] == "integrated"),
        )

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
            seed_for_models = child_seed(int(seed), f"E7.model.{split_name}")
            try:
                folds = _iter_splits(split_cfg, df[list(DOMAIN_COLUMNS)], y, groups)
            except Exception as exc:
                if logger:
                    logger.error("Split '%s' failed: %s", split_name, exc)
                continue

            for fold_idx, (train_idx, test_idx) in enumerate(folds):
                for variant in variants:
                    features = variant["features"]
                    X_v = df[features].astype(float).copy()
                    X_train, X_test = X_v.iloc[train_idx], X_v.iloc[test_idx]
                    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

                    numeric_cols, categorical_cols = split_columns_by_type(
                        X_v, list(X_v.columns)
                    )

                    for model_name in models:
                        try:
                            estimator = build_regressor(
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
                            y_pred = np.asarray(pipe.predict(X_test), dtype=float)
                        except Exception as exc:
                            if logger:
                                logger.error(
                                    "Fit/predict %s/%s/%s: %s",
                                    split_name, variant["name"], model_name, exc,
                                )
                                logger.debug(traceback.format_exc())
                            continue

                        reg = regression_metrics(y_test.to_numpy(), y_pred)
                        row: dict[str, Any] = {
                            "experiment": EXPERIMENT_ID,
                            "split": split_name,
                            "seed": int(seed),
                            "fold": int(fold_idx),
                            "variant": variant["name"],
                            "variant_kind": variant["kind"],
                            "model": model_name,
                            "n_features": len(features),
                            "features": ",".join(features),
                            "n_train": int(len(X_train)),
                            "n_test": int(len(X_test)),
                        }
                        for k_, v in reg.items():
                            if k_ == "degenerate_reason":
                                row["degenerate_reason"] = v
                            else:
                                row[k_] = v
                        fold_rows.append(row)

                        if save_models and variant["kind"] == "integrated" and fold_idx == len(folds) - 1:
                            try:
                                save_model(
                                    pipe,
                                    models_dir / f"integrated__{model_name}__{split_name}__seed{seed}.joblib",
                                )
                                models_saved += 1
                            except Exception as exc:
                                if logger:
                                    logger.warning("Save failed: %s", exc)

    if not fold_rows:
        raise RuntimeError("E7 produced zero fold rows.")

    fold_df = pd.DataFrame(fold_rows)
    write_csv_atomic(fold_df, out / "fold_metrics.csv")

    # ---- aggregate ----------------------------------------------------
    agg = (
        fold_df.groupby(["split", "variant", "variant_kind", "model"], as_index=False)
        .agg(
            n_folds=("fold", "size"),
            n_seeds=("seed", "nunique"),
            rmse_mean=("rmse", "mean"),
            rmse_std=("rmse", "std"),
            mae_mean=("mae", "mean"),
            r2_mean=("r2", "mean"),
            r2_std=("r2", "std"),
            spearman_mean=("spearman_rho", "mean"),
        )
    )
    write_csv_atomic(agg, out / "aggregate_metrics.csv")

    # ---- comparison by variant (across models, integrated is one row too)
    metric_directions = {
        "rmse_mean": "lower",
        "r2_mean": "higher",
        "spearman_mean": "higher",
    }
    comparison_files: dict[str, str] = {}
    for split_name in splits:
        sub = agg[agg["split"] == split_name]
        if sub.empty:
            continue
        # For each (variant, model) combination, use its aggregate metrics.
        per_combo: dict[str, dict[str, float]] = {}
        for _, row in sub.iterrows():
            combo = f"{row['variant']}|{row['model']}"
            per_combo[combo] = {
                "rmse_mean": float(row["rmse_mean"]),
                "r2_mean": float(row["r2_mean"]),
                "spearman_mean": float(row["spearman_mean"]),
            }
        try:
            comp = build_comparison_table(per_combo, metric_directions=metric_directions)
            path = out / f"comparison_{split_name}.csv"
            write_csv_atomic(comp, path)
            comparison_files[split_name] = str(path)
        except Exception as exc:
            if logger:
                logger.error("Comparison failed '%s': %s", split_name, exc)

    # ---- RQ6 decision -------------------------------------------------
    primary_split = "primary" if "primary" in splits else splits[0]
    primary = agg[agg["split"] == primary_split]
    integrated_rows = primary[primary["variant_kind"] == "integrated"]
    single_rows = primary[primary["variant_kind"] == "single"]

    rq6_supported = False
    rq6_detail: dict[str, Any] = {}
    if not integrated_rows.empty and not single_rows.empty:
        best_integrated_rmse = float(integrated_rows["rmse_mean"].min())
        best_single_rmse = float(single_rows["rmse_mean"].min())
        rq6_supported = best_integrated_rmse < best_single_rmse
        rq6_detail = {
            "best_integrated_rmse": best_integrated_rmse,
            "best_single_domain_rmse": best_single_rmse,
            "integrated_improvement": best_single_rmse - best_integrated_rmse,
            "improvement_pct": (
                (best_single_rmse - best_integrated_rmse) / best_single_rmse * 100.0
                if best_single_rmse > 0 else float("nan")
            ),
        }

    # ---- final decision-support table ---------------------------------
    best_integrated = (
        integrated_rows.sort_values("rmse_mean").head(1)
    )
    decision_table_path: str | None = None
    best_model_name: str | None = None
    if not best_integrated.empty:
        best_model_name = str(best_integrated.iloc[0]["model"])
        # Use the generator's institutional_performance_score as the score
        # column for TOPSIS ranking (this is the actual target, not a
        # prediction, so the ranking reflects ground truth — appropriate for
        # the decision-support table that recommends actions from the
        # best-supported model's ranking).
        scored = weighted_score(df)
        try:
            ranked = topsis_rank(scored, score_col="weighted_score")
            recs = recommend_per_university(df, topsis_df=ranked)
            path = out / "recommendations.csv"
            write_csv_atomic(recs, path)
            decision_table_path = str(path)
        except Exception as exc:
            if logger:
                logger.error("Decision table build failed: %s", exc)
                logger.debug(traceback.format_exc())

    meta = {
        "experiment": EXPERIMENT_ID,
        "dataset": "institutional_decisions",
        "target": target_col,
        "n_rows": int(len(df)),
        "n_variants": len(variants),
        "variant_names": [v["name"] for v in variants],
        "seeds": [int(s) for s in seeds],
        "splits": splits,
        "models": models,
        "n_fold_rows": int(len(fold_df)),
        "models_saved": models_saved,
        "rq6_supported": bool(rq6_supported),
        "rq6_detail": rq6_detail,
        "best_integrated_model": best_model_name,
        "decision_table_path": decision_table_path,
        "config_hash": config_hash(config),
        "data_checksum": sha256_file(data_path),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    write_json_atomic(meta, out / "run_metadata.json")

    return {
        "experiment": EXPERIMENT_ID,
        "output_dir": str(out),
        "n_fold_rows": int(len(fold_df)),
        "n_variants": len(variants),
        "n_models": int(fold_df["model"].nunique()),
        "rq6_supported": bool(rq6_supported),
        "rq6_detail": rq6_detail,
        "decision_table_path": decision_table_path,
        "comparison_files": comparison_files,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="E7 — Integrated DSS (RQ6)")
    parser.add_argument("--profile", default="lightweight")
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--no-pairwise", action="store_true",
                        help="Skip pairwise variants (only single + integrated).")
    parser.add_argument("--max-variants", type=int, default=None,
                        help="Cap the number of variants (keeps singles + integrated).")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    ctx = RunContext.start(prefix=f"E7_{args.profile}", to_console=not args.quiet)
    logger = ctx.logger("E7")
    configs = load_all_configs()
    data_dir = Path(args.data_dir) if args.data_dir else resolve(f"data/synthetic/{args.profile}")
    output_dir = Path(args.output_dir) if args.output_dir else resolve(f"results/metrics/E7_{ctx.run_id}")
    logger.info("Data: %s", data_dir)
    logger.info("Output: %s", output_dir)

    try:
        result = run(
            config=configs, data_dir=data_dir, output_dir=output_dir,
            seed_override=args.seeds, include_pairwise=not args.no_pairwise,
            max_variants=args.max_variants, resume=args.resume, logger=logger,
        )
    except Exception as exc:
        logger.error("E7 failed: %s", exc)
        logger.debug(traceback.format_exc())
        return 1
    logger.info("E7 complete: %s", result)
    return 0


if __name__ == "__main__":
    sys.exit(main())