"""E8 — Robustness under changing conditions.

Subject
-------
The subject is the integrated model from E7. The reference experiment,
feature set (DOMAIN_COLUMNS), and target are taken from
``experiment_07_integrated_dss`` in ``experiment_config.yaml``.

Perturbation axes
-----------------
Four axes, each with its configured levels:

- ``seed_variation``: refit with different seeds.
- ``noise_injection``: add Gaussian noise of the given standard deviation to
  every feature, then clip to [0, 1].
- ``subsampling``: fit only on the given fraction of the training set.
  The target array must be subsetted identically; see note below.
- ``distribution_shift``: add the given magnitude to every feature of a
  fraction of universities, then clip to [0, 1].

Fairness
--------
The training/test split is computed once per (seed, fold) using the same
strategy as E7. Every perturbation is applied to the training set only
(and for distribution_shift, to both train and test, because a deployment
shift would affect both). The test set for seed_variation, noise_injection,
and subsampling is identical across all levels of those axes, which is what
makes the robustness table a fair comparison rather than a comparison of
different test sets.

Subsampling target alignment
----------------------------
When the training set is subsampled, the target array must be subsampled
with the *same indices*. A previous version of this module passed the
subsampled X but the full y to ``pipe.fit``, which raises
``Found input variables with inconsistent numbers of samples``. The
correct pattern is used below: the indices are computed once and applied
to both X and y.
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

EXPERIMENT_ID = "E8"
EXPERIMENT_KEY = "experiment_08_robustness"
_REFERENCE_KEY = "experiment_07_integrated_dss"


def _iter_splits(
    split_cfg: dict[str, Any],
    X: pd.DataFrame,
    y: pd.Series,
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
    raise ValueError(f"E8 does not support split strategy '{strategy}'.")


def _apply_noise(X: pd.DataFrame, level: float, rng: np.random.Generator) -> pd.DataFrame:
    out = X.copy()
    for c in out.columns:
        if pd.api.types.is_numeric_dtype(out[c]):
            out[c] = (out[c].astype(float) + rng.normal(0.0, float(level), size=len(out))).clip(0.0, 1.0)
    return out


def _apply_distribution_shift(
    X: pd.DataFrame, universities: np.ndarray, magnitude: float, fraction: float,
    rng: np.random.Generator,
) -> pd.DataFrame:
    unique_uni = np.array(sorted(set(universities)))
    n_shift = max(1, int(round(len(unique_uni) * float(fraction))))
    if n_shift >= len(unique_uni):
        shifted = set(unique_uni.tolist())
    else:
        shifted = set(rng.choice(unique_uni, size=n_shift, replace=False).tolist())
    mask = np.array([u in shifted for u in universities])
    out = X.copy()
    for c in out.columns:
        if pd.api.types.is_numeric_dtype(out[c]):
            col = out[c].astype(float).to_numpy()
            col = col + mask * float(magnitude)
            out[c] = pd.Series(np.clip(col, 0.0, 1.0), index=out.index)
    return out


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
    dataset_cfg = config["dataset"]

    seeds = list(seed_override) if seed_override else list(global_cfg["seeds"])
    out = ensure_dir(Path(output_dir))

    data_path = Path(data_dir) / "institutional_decisions.csv"
    if not data_path.is_file():
        raise FileNotFoundError(f"institutional_decisions.csv not found: {data_path}")

    df = read_csv(data_path)
    target_col = str(ref_cfg["target"]["column"])
    if target_col not in df.columns:
        raise KeyError(f"Target '{target_col}' not in institutional_decisions.csv.")

    y_raw = df[target_col].astype("Float64").astype(float)
    mask = y_raw.notna().to_numpy()
    df = df.loc[mask].reset_index(drop=True)
    y = y_raw.loc[mask].reset_index(drop=True)

    universities = df["university_id"].astype(str).to_numpy()
    X_full = df[list(DOMAIN_COLUMNS)].astype(float).copy()

    primary_split = ref_cfg["splits"][0] if ref_cfg.get("splits") else "primary"
    split_cfg = model_cfg["cross_validation"].get(primary_split)
    if split_cfg is None:
        raise KeyError(f"No cross_validation entry '{primary_split}'.")

    model_name = (ref_cfg.get("models") or ["gradient_boosting_regressor"])[0]

    shift_cfg = dataset_cfg.get("distribution_shift", {})
    shift_fraction = float(shift_cfg.get("shift_fraction", 0.15))

    perturbation_cfg = {p["name"]: p for p in exp_cfg.get("perturbations", [])}

    numeric_cols, categorical_cols = split_columns_by_type(X_full, list(X_full.columns))

    rows: list[dict[str, Any]] = []

    for split_seed in seeds:
        try:
            folds = _iter_splits(split_cfg, X_full, y)
        except Exception as exc:
            if logger:
                logger.error("Split failed for seed %s: %s", split_seed, exc)
            continue

        for fold_idx, (train_idx, test_idx) in enumerate(folds):
            X_train_base = X_full.iloc[train_idx]
            X_test = X_full.iloc[test_idx]
            y_train = y.iloc[train_idx]
            y_test = y.iloc[test_idx]
            uni_train = universities[train_idx]
            uni_test = universities[test_idx]

            # FIX: _fit_and_score now takes y_train explicitly. The previous
            # version captured y_train from the enclosing scope, which
            # produced shape mismatch errors when the training X was
            # subsampled but the captured y was not.
            def _fit_and_score(
                X_train: pd.DataFrame,
                y_train_local: pd.Series,
                X_test_: pd.DataFrame,
                seed_val: int,
            ) -> dict[str, float]:
                estimator = build_regressor(model_name, model_cfg, random_state=seed_val)
                preproc = build_preprocessing_pipeline(
                    numeric_columns=numeric_cols, categorical_columns=categorical_cols
                )
                pipe = Pipeline([("preprocessing", preproc), ("model", estimator)])
                pipe.fit(X_train, y_train_local)
                y_pred = np.asarray(pipe.predict(X_test_), dtype=float)
                m = regression_metrics(y_test.to_numpy(), y_pred)
                return {"rmse": m["rmse"], "r2": m["r2"], "spearman_rho": m["spearman_rho"]}

            # ---- axis: seed_variation --------------------------------------
            p = perturbation_cfg.get("seed_variation", {})
            if p.get("enabled", False):
                for level in p.get("seeds", seeds):
                    try:
                        met = _fit_and_score(
                            X_train_base, y_train, X_test,
                            child_seed(int(level), f"E8.seed.{fold_idx}")
                        )
                    except Exception as exc:
                        if logger:
                            logger.warning("seed_variation level=%s failed: %s", level, exc)
                        continue
                    rows.append({
                        "axis": "seed_variation", "level": float(level),
                        "split": primary_split, "fold": int(fold_idx),
                        "seed": int(split_seed), "model": model_name,
                        **met,
                    })

            # ---- axis: noise_injection -------------------------------------
            p = perturbation_cfg.get("noise_injection", {})
            if p.get("enabled", False):
                for level in p.get("levels", [0.0, 0.05, 0.10, 0.20]):
                    rng = np.random.default_rng(
                        child_seed(int(split_seed), f"E8.noise.{fold_idx}.{level}")
                    )
                    X_train_n = _apply_noise(X_train_base, float(level), rng)
                    try:
                        met = _fit_and_score(
                            X_train_n, y_train, X_test,
                            child_seed(int(split_seed), f"E8.model.noise.{fold_idx}.{level}")
                        )
                    except Exception as exc:
                        if logger:
                            logger.warning("noise level=%s failed: %s", level, exc)
                        continue
                    rows.append({
                        "axis": "noise_injection", "level": float(level),
                        "split": primary_split, "fold": int(fold_idx),
                        "seed": int(split_seed), "model": model_name,
                        **met,
                    })

            # ---- axis: subsampling -----------------------------------------
            p = perturbation_cfg.get("subsampling", {})
            if p.get("enabled", False):
                for level in p.get("fractions", [0.25, 0.50, 0.75, 1.00]):
                    frac = float(level)
                    # FIX: build the index array once and apply it to both
                    # X and y so shapes stay aligned.
                    if frac >= 1.0:
                        X_sub = X_train_base
                        y_sub = y_train
                    else:
                        rng = np.random.default_rng(
                            child_seed(int(split_seed), f"E8.sub.{fold_idx}.{frac}")
                        )
                        n_keep = max(10, int(round(len(X_train_base) * frac)))
                        idx = rng.choice(len(X_train_base), size=n_keep, replace=False)
                        X_sub = X_train_base.iloc[idx]
                        y_sub = y_train.iloc[idx]
                    try:
                        met = _fit_and_score(
                            X_sub, y_sub, X_test,
                            child_seed(int(split_seed), f"E8.model.sub.{fold_idx}.{frac}")
                        )
                    except Exception as exc:
                        if logger:
                            logger.warning("subsample frac=%s failed: %s", level, exc)
                        continue
                    rows.append({
                        "axis": "subsampling", "level": float(level),
                        "split": primary_split, "fold": int(fold_idx),
                        "seed": int(split_seed), "model": model_name,
                        **met,
                    })

            # ---- axis: distribution_shift ----------------------------------
            p = perturbation_cfg.get("distribution_shift", {})
            if p.get("enabled", False):
                for level in p.get("magnitudes", [0.10, 0.20, 0.30]):
                    rng = np.random.default_rng(
                        child_seed(int(split_seed), f"E8.shift.{fold_idx}.{level}")
                    )
                    X_train_s = _apply_distribution_shift(
                        X_train_base, uni_train, float(level), shift_fraction, rng
                    )
                    X_test_s = _apply_distribution_shift(
                        X_test, uni_test, float(level), shift_fraction,
                        np.random.default_rng(
                            child_seed(int(split_seed), f"E8.shift_test.{fold_idx}.{level}")
                        ),
                    )
                    try:
                        met = _fit_and_score(
                            X_train_s, y_train, X_test_s,
                            child_seed(int(split_seed), f"E8.model.shift.{fold_idx}.{level}")
                        )
                    except Exception as exc:
                        if logger:
                            logger.warning("shift mag=%s failed: %s", level, exc)
                        continue
                    rows.append({
                        "axis": "distribution_shift", "level": float(level),
                        "split": primary_split, "fold": int(fold_idx),
                        "seed": int(split_seed), "model": model_name,
                        **met,
                    })

    if not rows:
        raise RuntimeError("E8 produced zero rows. Check the perturbations config.")

    df_out = pd.DataFrame(rows)
    write_csv_atomic(df_out, out / "robustness.csv")

    agg = (
        df_out.groupby(["axis", "level"], as_index=False)
        .agg(
            n_fits=("fold", "size"),
            rmse_mean=("rmse", "mean"),
            rmse_std=("rmse", "std"),
            r2_mean=("r2", "mean"),
            r2_std=("r2", "std"),
            spearman_mean=("spearman_rho", "mean"),
        )
    )
    write_csv_atomic(agg, out / "robustness_aggregated.csv")

    # Report which axes / levels were actually executed (for diagnostics).
    executed_levels: dict[str, list[float]] = {}
    for axis, group in df_out.groupby("axis"):
        executed_levels[str(axis)] = sorted({float(x) for x in group["level"].unique()})

    meta = {
        "experiment": EXPERIMENT_ID,
        "reference_experiment": _REFERENCE_KEY,
        "subject_model": model_name,
        "subject_features": list(DOMAIN_COLUMNS),
        "split": primary_split,
        "seeds": [int(s) for s in seeds],
        "shift_fraction": shift_fraction,
        "n_rows": int(len(df_out)),
        "axes": sorted({str(a) for a in df_out["axis"].unique()}),
        "executed_levels": executed_levels,
        "config_hash": config_hash(config),
        "data_checksum": sha256_file(data_path),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    write_json_atomic(meta, out / "run_metadata.json")

    return {
        "experiment": EXPERIMENT_ID,
        "output_dir": str(out),
        "n_rows": int(len(df_out)),
        "axes": meta["axes"],
        "executed_levels": executed_levels,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="E8 — Robustness")
    parser.add_argument("--profile", default="lightweight")
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    ctx = RunContext.start(prefix=f"E8_{args.profile}", to_console=not args.quiet)
    logger = ctx.logger("E8")
    configs = load_all_configs()
    data_dir = Path(args.data_dir) if args.data_dir else resolve(f"data/synthetic/{args.profile}")
    output_dir = Path(args.output_dir) if args.output_dir else resolve(f"results/metrics/E8_{ctx.run_id}")
    logger.info("Data: %s", data_dir)
    logger.info("Output: %s", output_dir)

    try:
        result = run(
            config=configs, data_dir=data_dir, output_dir=output_dir,
            seed_override=args.seeds, resume=args.resume, logger=logger,
        )
    except Exception as exc:
        logger.error("E8 failed: %s", exc)
        logger.debug(traceback.format_exc())
        return 1
    logger.info("E8 complete: %s", result)
    return 0


if __name__ == "__main__":
    sys.exit(main())