"""E9 — Feature group ablation.

Design
------
The subject is E7's integrated regressor over ``DOMAIN_COLUMNS`` (the eight
domain features). For each ablation target, E9 fits the same regressor with
the target's feature(s) removed, on the same primary split and seeds, and
reports:

- ``rmse_with_ablation``: RMSE of the ablated model.
- ``baseline_rmse``: RMSE of the integrated model with all features.
- ``delta_rmse``: ``rmse_with_ablation - baseline_rmse``. Positive = removing
  the feature hurt performance, i.e. the feature contributed. Negative =
  removing it helped, i.e. the feature was noise for this model.

Ablation targets
----------------
The list is read from ``experiment_09_ablation.feature_groups_to_ablate``
in ``experiment_config.yaml``. Each entry is resolved in the reference
dataset (``institutional_decisions``):

- If it names a feature → ablate that feature.
- If it names a feature group → ablate every feature in that group.
- If neither → skip the entry and record the reason.

If none of the entries resolve (which is the case for the default config,
because it lists groups from other datasets), E9 falls back to the schema's
five domain-feature groups. This fallback is documented in the run metadata
under ``resolution``.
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

from src.data_generation.schema import get_spec
from src.decision_support.multicriteria_analysis import DOMAIN_COLUMNS
from src.evaluation.regression_metrics import regression_metrics
from src.feature_engineering.preprocessing import build_preprocessing_pipeline, split_columns_by_type
from src.models import build_regressor
from src.utils.config_loader import config_hash, load_all_configs
from src.utils.hashing import sha256_file
from src.utils.io_utils import read_csv, write_csv_atomic, write_json_atomic
from src.utils.logging_utils import RunContext
from src.utils.paths import ensure_dir, resolve
from src.utils.seed_utils import child_seed

EXPERIMENT_ID = "E9"
EXPERIMENT_KEY = "experiment_09_ablation"
_REFERENCE_KEY = "experiment_07_integrated_dss"


def _iter_splits(
    split_cfg: dict[str, Any], X: pd.DataFrame, y: pd.Series
) -> list[tuple[np.ndarray, np.ndarray]]:
    strategy = str(split_cfg["strategy"])
    if strategy == "stratified_kfold":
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
    raise ValueError(f"E9 does not support split strategy '{strategy}'.")


def _resolve_ablation_targets(
    raw_targets: list[str],
    dataset_spec,
    logger,
) -> tuple[list[tuple[str, list[str]]], dict[str, Any]]:
    """Resolve the config's ablation list to concrete feature lists.

    Returns ``(targets, resolution)`` where ``targets`` is a list of
    ``(name, features_to_remove)`` and ``resolution`` is a dict documenting
    what was resolved and what fell back.
    """
    feature_set = set(DOMAIN_COLUMNS)
    groups = {g: [] for g in dataset_spec.feature_groups()}
    for col in dataset_spec.columns:
        if col.role.value == "feature" and col.feature_group and col.name in feature_set:
            groups[col.feature_group].append(col.name)

    targets: list[tuple[str, list[str]]] = []
    skipped: list[dict[str, str]] = []
    for name in raw_targets:
        if name in feature_set:
            targets.append((f"feature:{name}", [name]))
            continue
        if name in groups and groups[name]:
            targets.append((f"group:{name}", list(groups[name])))
            continue
        skipped.append({"name": name, "reason": "not a feature or feature group of the reference dataset"})

    fallback_used = False
    if not targets:
        for g, feats in groups.items():
            if feats:
                targets.append((f"group:{g}", list(feats)))
        fallback_used = True

    resolution = {
        "requested": list(raw_targets),
        "resolved": [{"name": n, "features": f} for n, f in targets],
        "skipped": skipped,
        "fallback_used": fallback_used,
    }
    return targets, resolution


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
    ref_cfg = config["experiment"][_REFERENCE_KEY]
    global_cfg = config["experiment"]["global"]
    model_cfg = config["model"]

    seeds = list(seed_override) if seed_override else list(global_cfg["seeds"])
    out = ensure_dir(Path(output_dir))

    data_path = Path(data_dir) / "institutional_decisions.csv"
    if not data_path.is_file():
        raise FileNotFoundError(f"institutional_decisions.csv not found: {data_path}")

    df = read_csv(data_path)
    target_col = str(ref_cfg["target"]["column"])
    y_raw = df[target_col].astype("Float64").astype(float)
    mask = y_raw.notna().to_numpy()
    df = df.loc[mask].reset_index(drop=True)
    y = y_raw.loc[mask].reset_index(drop=True)

    X_full = df[list(DOMAIN_COLUMNS)].astype(float).copy()

    primary_split = ref_cfg["splits"][0] if ref_cfg.get("splits") else "primary"
    split_cfg = model_cfg["cross_validation"].get(primary_split)
    if split_cfg is None:
        raise KeyError(f"No cross_validation entry '{primary_split}'.")

    model_name = (ref_cfg.get("models") or ["gradient_boosting_regressor"])[0]
    dataset_spec = get_spec("institutional_decisions")

    raw_targets = list(exp_cfg.get("feature_groups_to_ablate", []))
    targets, resolution = _resolve_ablation_targets(raw_targets, dataset_spec, logger)
    if logger:
        logger.info(
            "E9: %d ablation targets (%d requested, fallback=%s)",
            len(targets), len(raw_targets), resolution["fallback_used"],
        )

    rows: list[dict[str, Any]] = []

    for seed in seeds:
        try:
            folds = _iter_splits(split_cfg, X_full, y)
        except Exception as exc:
            if logger:
                logger.error("Split failed for seed %s: %s", seed, exc)
            continue

        for fold_idx, (train_idx, test_idx) in enumerate(folds):
            X_train_full = X_full.iloc[train_idx]
            X_test_full = X_full.iloc[test_idx]
            y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

            def _fit(used_features: list[str]) -> dict[str, float]:
                X_train = X_train_full[used_features]
                X_test = X_test_full[used_features]
                numeric_cols, categorical_cols = split_columns_by_type(X_train, list(X_train.columns))
                estimator = build_regressor(
                    model_name, model_cfg,
                    random_state=child_seed(int(seed), f"E9.{fold_idx}.{len(used_features)}"),
                )
                preproc = build_preprocessing_pipeline(
                    numeric_columns=numeric_cols, categorical_columns=categorical_cols
                )
                pipe = Pipeline([("preprocessing", preproc), ("model", estimator)])
                pipe.fit(X_train, y_train)
                y_pred = np.asarray(pipe.predict(X_test), dtype=float)
                m = regression_metrics(y_test.to_numpy(), y_pred)
                return {"rmse": m["rmse"], "r2": m["r2"], "mae": m["mae"]}

            # Baseline: all features.
            try:
                baseline = _fit(list(DOMAIN_COLUMNS))
            except Exception as exc:
                if logger:
                    logger.warning("baseline fit failed fold=%d: %s", fold_idx, exc)
                continue

            rows.append({
                "ablation": "baseline_all_features",
                "removed_features": "",
                "split": primary_split, "fold": int(fold_idx), "seed": int(seed),
                "model": model_name, "n_features_used": len(DOMAIN_COLUMNS),
                "rmse": baseline["rmse"], "r2": baseline["r2"], "mae": baseline["mae"],
                "baseline_rmse": baseline["rmse"],
                "delta_rmse": 0.0,
            })

            # Each ablation target.
            for target_name, remove_feats in targets:
                keep = [f for f in DOMAIN_COLUMNS if f not in remove_feats]
                if not keep:
                    if logger:
                        logger.warning("Skipping ablation %s: would remove all features", target_name)
                    continue
                try:
                    m = _fit(keep)
                except Exception as exc:
                    if logger:
                        logger.warning("Ablation %s failed: %s", target_name, exc)
                    continue
                rows.append({
                    "ablation": target_name,
                    "removed_features": ",".join(remove_feats),
                    "split": primary_split, "fold": int(fold_idx), "seed": int(seed),
                    "model": model_name, "n_features_used": len(keep),
                    "rmse": m["rmse"], "r2": m["r2"], "mae": m["mae"],
                    "baseline_rmse": baseline["rmse"],
                    "delta_rmse": m["rmse"] - baseline["rmse"],
                })

    if not rows:
        raise RuntimeError("E9 produced zero rows.")

    df_out = pd.DataFrame(rows)
    write_csv_atomic(df_out, out / "ablation.csv")

    agg = (
        df_out.groupby("ablation", as_index=False)
        .agg(
            n_fits=("fold", "size"),
            rmse_mean=("rmse", "mean"),
            rmse_std=("rmse", "std"),
            r2_mean=("r2", "mean"),
            baseline_rmse_mean=("baseline_rmse", "mean"),
            delta_rmse_mean=("delta_rmse", "mean"),
            delta_rmse_std=("delta_rmse", "std"),
            n_features_used=("n_features_used", "first"),
            removed_features=("removed_features", "first"),
        )
        .sort_values("delta_rmse_mean", ascending=False)
        .reset_index(drop=True)
    )
    write_csv_atomic(agg, out / "ablation_aggregated.csv")

    meta = {
        "experiment": EXPERIMENT_ID,
        "reference_experiment": _REFERENCE_KEY,
        "subject_model": model_name,
        "subject_features": list(DOMAIN_COLUMNS),
        "split": primary_split,
        "seeds": [int(s) for s in seeds],
        "resolution": resolution,
        "n_rows": int(len(df_out)),
        "n_targets": len({r["ablation"] for r in rows}),
        "config_hash": config_hash(config),
        "data_checksum": sha256_file(data_path),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    write_json_atomic(meta, out / "run_metadata.json")

    return {
        "experiment": EXPERIMENT_ID,
        "output_dir": str(out),
        "n_rows": int(len(df_out)),
        "n_targets": meta["n_targets"],
        "fallback_used": bool(resolution["fallback_used"]),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="E9 — Feature Group Ablation")
    parser.add_argument("--profile", default="lightweight")
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    ctx = RunContext.start(prefix=f"E9_{args.profile}", to_console=not args.quiet)
    logger = ctx.logger("E9")
    configs = load_all_configs()
    data_dir = Path(args.data_dir) if args.data_dir else resolve(f"data/synthetic/{args.profile}")
    output_dir = Path(args.output_dir) if args.output_dir else resolve(f"results/metrics/E9_{ctx.run_id}")
    logger.info("Data: %s", data_dir)
    logger.info("Output: %s", output_dir)

    try:
        result = run(
            config=configs, data_dir=data_dir, output_dir=output_dir,
            seed_override=args.seeds, resume=args.resume, logger=logger,
        )
    except Exception as exc:
        logger.error("E9 failed: %s", exc)
        logger.debug(traceback.format_exc())
        return 1
    logger.info("E9 complete: %s", result)
    return 0


if __name__ == "__main__":
    sys.exit(main())