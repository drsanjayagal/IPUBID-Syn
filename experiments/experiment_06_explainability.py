"""E6 — Explainable AI for institutional decisions.

This experiment consumes fitted models from E1, E2, and E5 and explains
their predictions. It does not fit any new models.

Feature-set alignment
---------------------
E6 explains each fitted model on **the same feature set the source
experiment used**:

- E1 (students): ``build_feature_matrix(dataset_name='students').X``
- E2 (marketing_campaigns): ``build_feature_matrix(...).X``
- E5 (defi_transactions): ``src.defi.risk_engine.engineered_features(df)``

E5 fitted its models on the engineered 10-column matrix (log-amount,
one-hot repayment, normalized collateral), not on the raw 7-column schema
features. Loading the raw features for defi produces "columns are missing"
errors on every E5 model.

PDP feature space
-----------------
After the pipeline is loaded, we compute ``X_prep = transform.transform(X)``
and use ``X_prep`` plus the underlying ``estimator`` (not the pipeline) for
both SHAP and partial dependence. This means both methods operate on the
**transformed** feature space (e.g. ``numeric__website_visits``), which is
the only space in which SHAP and PDP can consistently explain a model
trained behind a ColumnTransformer. Passing the raw X to PDP while
requesting transformed feature names is what caused the
``feature 'numeric__website_visits' not in X.columns`` failure in previous
runs.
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

try:
    from src.explainability.shap_analysis import (
        ShapUnavailableError,
        compute_shap_values,
        global_summary,
        local_explanation,
    )
    _HAS_SHAP_ANALYSIS = True
except ImportError:  # pragma: no cover
    ShapUnavailableError = Exception  # type: ignore[misc,assignment]
    compute_shap_values = global_summary = local_explanation = None  # type: ignore[assignment]
    _HAS_SHAP_ANALYSIS = False

try:
    from src.explainability.permutation_importance import permutation_importance_table
    _HAS_PERM = True
except ImportError:  # pragma: no cover
    permutation_importance_table = None  # type: ignore[assignment]
    _HAS_PERM = False

try:
    from src.explainability.partial_dependence import (
        compute_partial_dependence,
        MAX_GRID_RESOLUTION,
    )
    _HAS_PDP = True
except ImportError:  # pragma: no cover
    compute_partial_dependence = None  # type: ignore[assignment]
    MAX_GRID_RESOLUTION = 100
    _HAS_PDP = False

try:
    from src.explainability.explanation_report import build_explanation_report
    _HAS_REPORT = True
except ImportError:  # pragma: no cover
    build_explanation_report = None  # type: ignore[assignment]
    _HAS_REPORT = False

from src.defi.risk_engine import engineered_features as defi_engineered_features
from src.feature_engineering.feature_builder import build_feature_matrix
from src.models import load_model
from src.utils.config_loader import config_hash, load_all_configs
from src.utils.io_utils import read_csv, write_csv_atomic, write_json_atomic
from src.utils.logging_utils import RunContext
from src.utils.paths import ensure_dir, resolve
from src.utils.seed_utils import child_seed

EXPERIMENT_ID = "E6"
EXPERIMENT_KEY = "experiment_06_explainability"

_SOURCE_MAP: dict[str, dict[str, Any]] = {
    "experiment_01_engagement": {
        "dataset": "students", "target": "engagement_score",
        "task": "regression", "model_dir_prefix": "E1",
        "loader": "feature_builder",
    },
    "experiment_02_marketing": {
        "dataset": "marketing_campaigns", "target": "converted",
        "task": "classification", "model_dir_prefix": "E2",
        "loader": "feature_builder",
    },
    "experiment_05_defi": {
        "dataset": "defi_transactions", "target": "financial_risk_label",
        "task": "classification", "model_dir_prefix": "E5",
        "loader": "defi_engineered",
    },
}

_CSV_FOR_DATASET = {
    "students": "students.csv",
    "marketing_campaigns": "marketing_campaigns.csv",
    "defi_transactions": "defi_transactions.csv",
}


def _load_source_data(
    dataset_name: str, loader_kind: str, data_dir: Path
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series | None]:
    fname = _CSV_FOR_DATASET.get(dataset_name)
    if fname is None:
        raise ValueError(f"E6 does not know how to load dataset '{dataset_name}'.")
    path = data_dir / fname
    if not path.is_file():
        raise FileNotFoundError(f"Source dataset not found: {path}")

    df = read_csv(path)
    if loader_kind == "defi_engineered":
        X = defi_engineered_features(df)
        y_series = df["financial_risk_label"].astype("Float64").astype(float).fillna(0.0).astype(int)
        return X, df, y_series

    fm = build_feature_matrix(dataset_name=dataset_name, data=df, target=None)
    return fm.X, df, fm.y


def _explain_one(
    *,
    model_path: Path,
    X: pd.DataFrame,
    y: pd.Series | None,
    task: str,
    dataset: str,
    target: str,
    shap_cfg: dict[str, Any],
    perm_cfg: dict[str, Any],
    pdp_cfg: dict[str, Any],
    seed: int,
    out_dir: Path,
    logger,
) -> dict[str, Any]:
    from sklearn.pipeline import Pipeline

    loaded = load_model(model_path)
    if isinstance(loaded, Pipeline):
        estimator = loaded.named_steps["model"]
        transform = loaded.named_steps["preprocessing"]
        X_prep = transform.transform(X)
        feature_names = list(transform.get_feature_names_out())
    else:
        estimator = loaded
        X_prep = X.to_numpy(dtype=float)
        feature_names = list(X.columns)

    # A single DataFrame in transformed-feature space that both SHAP and PDP
    # will operate on. Index = original row index so downstream merging works.
    X_prep_df = pd.DataFrame(X_prep, columns=feature_names, index=X.index)

    result: dict[str, Any] = {
        "model_path": str(model_path),
        "estimator_name": type(estimator).__name__,
        "status": "OK",
        "skipped_reason": None,
        "shap_ran": False,
        "permutation_ran": False,
        "pdp_ran": False,
        "report_built": False,
    }
    reasons: list[str] = []

    # ---- SHAP --------------------------------------------------------
    shap_summary_df = pd.DataFrame()
    shap_local_dict: dict[Any, list[dict[str, Any]]] = {}
    if not _HAS_SHAP_ANALYSIS:
        reasons.append("shap_analysis module missing")
    else:
        n_background = int(shap_cfg.get("background_samples", 200))
        n_explain = int(shap_cfg.get("explained_samples", 1000))
        try:
            if len(X_prep_df) > n_background + n_explain:
                rng = np.random.default_rng(child_seed(seed, "E6.shap"))
                idx = rng.choice(len(X_prep_df), size=n_background + n_explain, replace=False)
                sample = X_prep_df.iloc[idx]
                background = sample.iloc[:n_background]
                explained = sample.iloc[n_background:]
            else:
                background = X_prep_df.head(min(n_background, len(X_prep_df)))
                explained = X_prep_df.tail(min(n_explain, max(0, len(X_prep_df) - n_background)))

            shap_df = compute_shap_values(
                estimator, explained, background,
                task=task, feature_names=feature_names,
            )
            shap_summary_df = global_summary(shap_df, top_k=shap_cfg.get("top_k_features"))
            for i in range(min(5, len(shap_df))):
                row_index = shap_df.index[i]
                shap_local_dict[row_index] = local_explanation(shap_df, row_index, top_k=10)
            write_csv_atomic(shap_df, out_dir / "shap_values.csv", index=True)
            result["shap_ran"] = True
        except ShapUnavailableError as exc:
            reasons.append(f"SHAP: {exc}")
            if logger:
                logger.warning("SHAP skipped for %s: %s", model_path.name, exc)
        except Exception as exc:
            reasons.append(f"SHAP error: {exc}")
            if logger:
                logger.error("SHAP failed for %s: %s", model_path.name, exc)

    # ---- permutation importance --------------------------------------
    perm_df = pd.DataFrame()
    if not _HAS_PERM:
        reasons.append("permutation_importance module missing")
    elif y is None or len(X) != len(y):
        reasons.append("permutation importance requires aligned X and y")
    else:
        try:
            n_samples = perm_cfg.get("n_samples")
            if n_samples is not None and len(X) > n_samples:
                rng = np.random.default_rng(child_seed(seed, "E6.perm"))
                idx = rng.choice(len(X), size=int(n_samples), replace=False)
                X_perm, y_perm = X.iloc[idx], y.iloc[idx]
            else:
                X_perm, y_perm = X, y
            perm_df = permutation_importance_table(
                loaded, X_perm, y_perm,
                task=task,
                scoring=None,
                n_repeats=int(perm_cfg.get("n_repeats", 10)),
                random_state=child_seed(seed, "E6.perm_rs"),
            )
            write_csv_atomic(perm_df, out_dir / "permutation_importance.csv")
            result["permutation_ran"] = True
        except Exception as exc:
            reasons.append(f"permutation importance error: {exc}")
            if logger:
                logger.warning("Permutation importance failed for %s: %s", model_path.name, exc)

    # ---- partial dependence ------------------------------------------
    # NOTE: PDP operates on the TRANSFORMED feature space (X_prep_df) and
    # the underlying estimator — the same space and object SHAP uses. This
    # is what makes the transformed feature names (e.g. numeric__x) valid
    # as the ``features`` argument.
    pdp_df = pd.DataFrame()
    if not _HAS_PDP:
        reasons.append("partial_dependence module missing")
    else:
        try:
            top_k = int(pdp_cfg.get("top_k_features", 6))
            resolution = min(int(pdp_cfg.get("grid_resolution", 50)), MAX_GRID_RESOLUTION)
            if not shap_summary_df.empty:
                top_features = list(shap_summary_df.head(top_k)["feature"])
            elif not perm_df.empty:
                top_features = list(perm_df.head(top_k)["feature"])
            else:
                top_features = list(feature_names[:top_k])
            present = [f for f in top_features if f in feature_names]
            if present:
                pdp_df = compute_partial_dependence(
                    estimator, X_prep_df, present, grid_resolution=resolution,
                )
                write_csv_atomic(pdp_df, out_dir / "partial_dependence.csv")
                result["pdp_ran"] = True
        except Exception as exc:
            reasons.append(f"PDP error: {exc}")
            if logger:
                logger.warning("PDP failed for %s: %s", model_path.name, exc)

    # ---- report ------------------------------------------------------
    if not _HAS_REPORT:
        reasons.append("explanation_report module missing")
    else:
        try:
            report = build_explanation_report(
                estimator_name=type(estimator).__name__,
                dataset=dataset, target=target, task=task,
                shap_summary=shap_summary_df,
                shap_local_examples=shap_local_dict,
                permutation_importance=perm_df,
                partial_dependence=pdp_df,
                metadata={
                    "source_model_path": str(model_path),
                    "seed": int(seed),
                    "n_features": len(feature_names),
                    "feature_names": feature_names,
                    "n_shap_explained": int(len(shap_summary_df)),
                    "n_permutation_rows": int(len(perm_df)),
                    "n_pdp_rows": int(len(pdp_df)),
                    "skipped": reasons,
                },
            )
            write_json_atomic(report.to_dict(), out_dir / "explanation_report.json")
            result["report_built"] = True
        except Exception as exc:
            reasons.append(f"report error: {exc}")

    if reasons:
        result["skipped_reason"] = "; ".join(reasons)
        if not any([
            result["shap_ran"], result["permutation_ran"],
            result["pdp_ran"], result["report_built"],
        ]):
            result["status"] = "SKIPPED"

    return result


def run(
    *,
    config: dict[str, Any],
    data_dir: str | Path,
    models_root: str | Path,
    output_dir: str | Path,
    seed_override: list[int] | None = None,
    resume: bool = False,
    logger=None,
) -> dict[str, Any]:
    exp_cfg = config["experiment"][EXPERIMENT_KEY]
    global_cfg = config["experiment"]["global"]
    seeds = list(seed_override) if seed_override else list(global_cfg["seeds"])
    out = ensure_dir(Path(output_dir))

    data_root = Path(data_dir)
    models_root = Path(models_root)
    source_keys = list(exp_cfg.get("explained_experiments", []))
    if not source_keys:
        raise ValueError("E6 config has no explained_experiments.")

    shap_cfg = exp_cfg.get("shap", {}) or {}
    perm_cfg = exp_cfg.get("permutation", {}) or {}
    pdp_cfg = exp_cfg.get("partial_dependence", {}) or {}

    all_results: list[dict[str, Any]] = []
    missing_models: dict[str, int] = {}

    for source_key in source_keys:
        info = _SOURCE_MAP.get(source_key)
        if info is None:
            if logger:
                logger.warning("E6: unknown source experiment '%s'", source_key)
            continue
        dataset = info["dataset"]; target = info["target"]
        task = info["task"]; prefix = info["model_dir_prefix"]
        loader_kind = info["loader"]

        try:
            X, df, y = _load_source_data(dataset, loader_kind, data_root)
        except FileNotFoundError as exc:
            if logger:
                logger.warning("E6: source dataset missing for '%s': %s", source_key, exc)
            missing_models[source_key] = -1
            continue

        if logger:
            logger.info(
                "E6 source %s: dataset=%s n=%d features=%d loader=%s",
                source_key, dataset, len(X), X.shape[1], loader_kind,
            )

        candidate_dirs = sorted(
            [d for d in Path(models_root).glob(f"{prefix}_*") if d.is_dir()]
        )
        model_paths: list[Path] = []
        for d in candidate_dirs:
            sub = d / "models"
            if sub.is_dir():
                model_paths.extend(sorted(sub.glob("*.joblib")))

        # Limit model count per source experiment to reduce peak memory and
        # wall-clock. Controlled by experiment_config.yaml.
        max_models = int(exp_cfg.get("max_models_per_source", 0))
        if max_models > 0 and len(model_paths) > max_models:
            if logger:
                logger.info(
                    "E6: limiting %s to %d of %d models (max_models_per_source)",
                    source_key, max_models, len(model_paths),
                )
            model_paths = model_paths[:max_models]

        if not model_paths:
            if logger:
                logger.warning(
                    "E6: no persisted models found for source '%s' under %s",
                    source_key, models_root,
                )
            missing_models[source_key] = 0
            continue
        missing_models[source_key] = len(model_paths)

        for model_path in model_paths:
            model_out = out / source_key / model_path.stem
            ensure_dir(model_out)
            seed = int(seeds[0]) if seeds else 42
            try:
                res = _explain_one(
                    model_path=model_path, X=X, y=y, task=task,
                    dataset=dataset, target=target,
                    shap_cfg=shap_cfg, perm_cfg=perm_cfg, pdp_cfg=pdp_cfg,
                    seed=seed, out_dir=model_out, logger=logger,
                )
                res["source_experiment"] = source_key
                res["dataset"] = dataset; res["target"] = target; res["task"] = task
                all_results.append(res)
            except Exception as exc:
                if logger:
                    logger.error(
                        "E6: unexpected error explaining %s: %s",
                        model_path.name, exc,
                    )
                    logger.debug(traceback.format_exc())

    if not all_results:
        raise RuntimeError(
            "E6 explained zero models. Ensure E1/E2/E5 have been run and "
            "have persisted models under results/metrics/E*/models/."
        )

    summary_df = pd.DataFrame([
        {
            "source_experiment": r["source_experiment"],
            "model_file": Path(r["model_path"]).name,
            "estimator_name": r["estimator_name"],
            "dataset": r["dataset"], "target": r["target"], "task": r["task"],
            "status": r["status"],
            "shap_ran": r["shap_ran"],
            "permutation_ran": r["permutation_ran"],
            "pdp_ran": r["pdp_ran"],
            "report_built": r["report_built"],
            "skipped_reason": r["skipped_reason"] or "",
        }
        for r in all_results
    ])
    write_csv_atomic(summary_df, out / "explained_models.csv")

    meta = {
        "experiment": EXPERIMENT_ID,
        "explained_experiments": source_keys,
        "n_models_attempted": len(all_results),
        "n_models_success": int((summary_df["status"] == "OK").sum()),
        "n_shap_ran": int(summary_df["shap_ran"].sum()),
        "n_pdp_ran": int(summary_df["pdp_ran"].sum()),
        "n_models_skipped": int((summary_df["status"] == "SKIPPED").sum()),
        "missing_models_by_source": {k: int(v) for k, v in missing_models.items()},
        "modules_available": {
            "shap_analysis": _HAS_SHAP_ANALYSIS,
            "permutation_importance": _HAS_PERM,
            "partial_dependence": _HAS_PDP,
            "explanation_report": _HAS_REPORT,
        },
        "config_hash": config_hash(config),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "required_predecessors": ["E1", "E2", "E5"],
        "shap_acceptance_set": "tree-based and linear estimators only",
    }
    write_json_atomic(meta, out / "run_metadata.json")

    return {
        "experiment": EXPERIMENT_ID,
        "output_dir": str(out),
        "n_models_attempted": len(all_results),
        "n_models_success": int((summary_df["status"] == "OK").sum()),
        "n_shap_ran": int(summary_df["shap_ran"].sum()),
        "n_pdp_ran": int(summary_df["pdp_ran"].sum()),
        "modules_available": meta["modules_available"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="E6 — Explainability")
    parser.add_argument("--profile", default="lightweight")
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--models-root", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    ctx = RunContext.start(prefix=f"E6_{args.profile}", to_console=not args.quiet)
    logger = ctx.logger("E6")
    configs = load_all_configs()
    data_dir = Path(args.data_dir) if args.data_dir else resolve(f"data/synthetic/{args.profile}")
    models_root = Path(args.models_root) if args.models_root else resolve("results/metrics")
    output_dir = Path(args.output_dir) if args.output_dir else resolve(f"results/metrics/E6_{ctx.run_id}")
    logger.info("Data: %s", data_dir)
    logger.info("Models root: %s", models_root)
    logger.info("Output: %s", output_dir)

    try:
        result = run(
            config=configs, data_dir=data_dir, models_root=models_root,
            output_dir=output_dir, seed_override=args.seeds,
            resume=args.resume, logger=logger,
        )
    except Exception as exc:
        logger.error("E6 failed: %s", exc)
        logger.debug(traceback.format_exc())
        return 1
    logger.info("E6 complete: %s", result)
    return 0


if __name__ == "__main__":
    sys.exit(main())