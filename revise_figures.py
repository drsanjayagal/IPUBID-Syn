#!/usr/bin/env python3
"""
revise_figures.py - Complete corrected version.

Reads results/summary/{exp}_{profile}.csv (produced by
scripts/aggregate_across_seeds.py) and per-run files under results/metrics/,
regenerates figures fig06 - fig16.

Fixes applied:
  * fig09:  calibration_table.csv uses 'mean_predicted' -> renamed
  * fig11:  plots the best model per variant (min RMSE across models)
  * fig14:  all_confidence_intervals.csv uses 'estimate' -> renamed
  * fig15:  handles NaN model labels; only calls legend when handles exist
  * fig16:  auto-detects closeness/university/decision column names
  * fig10:  picks seed=42 lightweight E6 folder when available

Usage:
    python revise_figures.py
    python revise_figures.py --profile lightweight
    python revise_figures.py --profile standard
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path("figures")
SUM = Path("results/summary")
METRICS = Path("results/metrics")
OUT.mkdir(parents=True, exist_ok=True)

PROFILE = "lightweight"

# Abbreviations for bar-chart labels
DISPLAY_NAMES = {
    "linear_regression": "LR",
    "random_forest_regressor": "RF",
    "gradient_boosting_regressor": "GB",
    "xgboost_regressor": "XGB",
    "logistic_regression": "LR",
    "decision_tree": "DT",
    "random_forest": "RF",
    "gradient_boosting": "GB",
    "xgboost": "XGB",
    "lightgbm": "LGBM",
    "svm": "SVM",
    "rule_baseline": "Rule",
    "isolation_forest": "IF",
    "local_outlier_factor": "LOF",
    "one_class_svm": "OCSVM",
}


# ============================================================================
# Helpers
# ============================================================================
def save(fig, name):
    p = OUT / name
    fig.savefig(p, dpi=300, bbox_inches="tight", format="jpg")
    plt.close(fig)
    print(f"wrote {p}")


def load_summary(exp):
    p = SUM / f"{exp}_{PROFILE}.csv"
    if not p.exists():
        print(f"  skip: {p} not found")
        return None
    df = pd.read_csv(p)
    if df.empty:
        print(f"  skip: {p} is empty")
        return None
    return df


def pick_col(df, *candidates):
    for c in candidates:
        if c in df.columns:
            return c
    return None


def metric_series(df, metric):
    """Return (means, sds, col_used) or (None, None, None)."""
    m = pick_col(df, f"{metric}_mean", metric,
                 f"{metric}_primary_mean", f"{metric}_primary")
    s = pick_col(df, f"{metric}_sd", f"{metric}_std")
    if m is None:
        return None, None, None
    means = pd.to_numeric(df[m], errors="coerce")
    sds = pd.to_numeric(df[s], errors="coerce") if s else pd.Series(
        [np.nan] * len(df))
    return means, sds, m


def display_labels(models):
    return [DISPLAY_NAMES.get(str(m), str(m)) for m in models]


def bar_with_sd(ax, labels, means, sds, title, ylabel, color="steelblue"):
    means = np.asarray(means, dtype=float)
    sds = np.nan_to_num(np.asarray(sds, dtype=float), nan=0.0)
    if np.all(sds == 0):
        ax.bar(labels, means, color=color)
    else:
        ax.bar(labels, means, yerr=sds, capsize=3, color=color)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.tick_params(axis="x", rotation=45)


def find_seed(folder):
    sp = folder / "seed.txt"
    if sp.exists():
        try:
            return int(sp.read_text().strip())
        except Exception:
            pass
    mj = folder / "run_metadata.json"
    if mj.exists():
        try:
            v = json.loads(mj.read_text()).get("seed")
            if v is not None:
                return int(v)
        except Exception:
            pass
    return None


# ============================================================================
# fig06: E1 / E2 / E5 model comparison
# ============================================================================
def fig06():
    e1 = load_summary("E1")
    e2 = load_summary("E2")
    e5 = load_summary("E5")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, df, metric, title in [
        (axes[0], e1, "r2", "(a) E1 R2"),
        (axes[1], e2, "f1", "(b) E2 F1"),
        (axes[2], e5, "f1", "(c) E5 F1"),
    ]:
        if df is None:
            ax.set_title(title + " (no data)")
            continue
        m, s, _ = metric_series(df, metric)
        if m is None:
            ax.set_title(title + f" (no '{metric}' metric)")
            continue
        labels = display_labels(df["model"])
        bar_with_sd(ax, labels, m.tolist(), s.tolist(), title,
                    metric.upper())
    fig.tight_layout()
    save(fig, "fig06_model_comparison.jpg")


# ============================================================================
# fig07: E3 anomaly detection
# ============================================================================
def fig07():
    e3 = load_summary("E3")
    if e3 is None:
        return
    pr_m, pr_s, _ = metric_series(e3, "pr_auc")
    rk_m, rk_s, _ = metric_series(e3, "recall_at_k")
    if pr_m is None and rk_m is None:
        print("  skip fig07: neither pr_auc nor recall_at_k found")
        return
    labels = display_labels(e3["model"])
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    if pr_m is not None:
        bar_with_sd(axes[0], labels, pr_m.tolist(), pr_s.tolist(),
                    "PR-AUC", "PR-AUC")
    else:
        axes[0].set_title("PR-AUC (no data)")
    if rk_m is not None:
        bar_with_sd(axes[1], labels, rk_m.tolist(), rk_s.tolist(),
                    "recall@k", "recall@k")
    else:
        axes[1].set_title("recall@k (no data)")
    fig.tight_layout()
    save(fig, "fig07_anomaly_detection.jpg")


# ============================================================================
# fig08: E4 retention association
# ============================================================================
def fig08():
    stats = {}
    candidates = sorted(METRICS.glob("E4_*"), reverse=True)
    for d in candidates:
        for p in d.glob("*association*.json"):
            try:
                stats = json.loads(p.read_text())
                break
            except Exception:
                continue
        if stats:
            break

    rp = stats.get("retention_rate_participants",
                   stats.get("retention_part", np.nan))
    rn = stats.get("retention_rate_non_participants",
                   stats.get("retention_non", np.nan))

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].bar(["Participating", "Non-participating"],
                [rp if np.isfinite(rp) else 0,
                 rn if np.isfinite(rn) else 0],
                color=["steelblue", "gray"])
    axes[0].set_ylim(0, 1)
    axes[0].set_title("Retention rate")

    axes[1].axis("off")
    chi2 = stats.get("chi2_stat", stats.get("chisq", np.nan))
    pchi = stats.get("chi2_pvalue", stats.get("p_chisq", np.nan))
    rho  = stats.get("spearman_rho", stats.get("spearman", np.nan))
    prho = stats.get("spearman_pvalue", stats.get("p_spearman", np.nan))
    axes[1].text(
        0.0, 0.8,
        f"chi2 = {chi2:.4f}\n"
        f"p    = {pchi:.2e}\n"
        f"rho  = {rho:.4f}\n"
        f"p    = {prho:.2e}",
        fontsize=12,
    )
    axes[1].set_title("Association statistics")
    fig.tight_layout()
    save(fig, "fig08_retention_analysis.jpg")


# ============================================================================
# fig09: E5 calibration (renames mean_predicted -> predicted_mean)
# ============================================================================
def fig09():
    frames = []
    for folder in METRICS.glob("E5_*"):
        f = folder / "calibration_table.csv"
        if not f.exists():
            continue
        try:
            df = pd.read_csv(f)
        except Exception:
            continue
        df["_seed"] = find_seed(folder)
        frames.append(df)

    if not frames:
        print("  skip fig09: no calibration_table.csv files")
        return

    cal = pd.concat(frames, ignore_index=True)

    # calibration_table.csv uses 'mean_predicted'
    if "mean_predicted" in cal.columns and "predicted_mean" not in cal.columns:
        cal = cal.rename(columns={"mean_predicted": "predicted_mean"})

    needed = {"model", "bin", "predicted_mean", "observed_rate"}
    if not needed <= set(cal.columns):
        print(f"  skip fig09: missing columns. Have {sorted(cal.columns)}; "
              f"need {sorted(needed)}")
        return

    if "split" in cal.columns:
        prim = cal[cal["split"] == "primary"]
        if not prim.empty:
            cal = prim

    cal = (cal.groupby(["model", "bin"], as_index=False)
              [["predicted_mean", "observed_rate"]].mean())

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot([0, 1], [0, 1], "k--", label="Perfect")
    for model, g in cal.groupby("model"):
        g = g.sort_values("bin")
        ax.plot(g["predicted_mean"], g["observed_rate"], "o-",
                label=str(model))
    ax.set_xlabel("Predicted probability")
    ax.set_ylabel("Observed frequency")
    ax.set_title("E5 calibration (10 quantile bins, mean over seeds)")
    ax.legend()
    fig.tight_layout()
    save(fig, "fig09_defi_calibration.jpg")


# ============================================================================
# fig10: SHAP summary
# ============================================================================
def fig10():
    panels = [
        ("experiment_01_engagement", "E1 students"),
        ("experiment_02_marketing",  "E2 marketing"),
        ("experiment_05_defi",       "E5 DeFi"),
    ]

    # Prefer E6 folder for seed 42 lightweight
    source = None
    for d in sorted(METRICS.glob("E6_*lightweight*"), reverse=True):
        if find_seed(d) == 42 and all((d / sub).exists()
                                       for sub, _ in panels):
            source = d
            break
    if source is None:
        for d in sorted(METRICS.glob("E6_*"), reverse=True):
            if all((d / sub).exists() for sub, _ in panels):
                source = d
                break
    if source is None:
        print("  skip fig10: no complete E6 folder")
        return
    print(f"  using E6 source: {source.name}")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, (sub, label) in zip(axes, panels):
        sub_dir = source / sub
        csv_files = list(sub_dir.glob("*shap*.csv"))
        if not csv_files:
            csv_files = list(sub_dir.glob("*.csv"))
        if not csv_files:
            ax.set_title(f"{label} (no CSV)")
            continue
        df = pd.read_csv(csv_files[0])

        feat_col = None
        for c in ["feature", "feature_name", "Feature", "name", "column"]:
            if c in df.columns:
                feat_col = c
                break
        if feat_col is None:
            feat_col = df.columns[0]

        val_col = None
        for c in ["mean_abs_shap", "mean_abs_value", "abs_mean",
                  "shap_value_abs_mean", "abs_shap"]:
            if c in df.columns:
                val_col = c
                break
        if val_col is None:
            nums = [c for c in df.columns
                    if pd.api.types.is_numeric_dtype(df[c])]
            val_col = nums[-1] if nums else df.columns[-1]

        if "model" in df.columns and df["model"].notna().any():
            first_model = sorted(df["model"].dropna().unique())[0]
            df = df[df["model"] == first_model]
            label = f"{label} ({first_model})"

        top = (df.sort_values(val_col, ascending=False).head(10)
                 .assign(_v=lambda x: pd.to_numeric(x[val_col],
                                                     errors="coerce")))
        ax.barh(top[feat_col].astype(str)[::-1],
                top["_v"][::-1], color="steelblue")
        ax.set_title(label)
        ax.tick_params(axis="y", labelsize=7)
    fig.tight_layout()
    save(fig, "fig10_shap_summary.jpg")


# ============================================================================
# fig11: E7 feature-set comparison (best model per variant)
# ============================================================================
def fig11():
    e7 = load_summary("E7")
    if e7 is None:
        return
    rmse_m, rmse_s, _ = metric_series(e7, "rmse")
    if rmse_m is None:
        print("  skip fig11: no rmse column")
        return
    e7 = e7.assign(_mean=rmse_m.values, _sd=rmse_s.values)

    # Best model per variant (min mean RMSE)
    best_rows = []
    for variant, g in e7.groupby("variant"):
        if g["_mean"].isna().all():
            continue
        idx = g["_mean"].idxmin()
        best_rows.append(g.loc[idx])

    if not best_rows:
        print("  skip fig11: no valid rows after grouping")
        return

    best = pd.DataFrame(best_rows).sort_values("_mean")
    labels = best["variant"].astype(str).tolist()
    means = best["_mean"].to_numpy(dtype=float)
    sds = np.nan_to_num(best["_sd"].to_numpy(dtype=float), nan=0.0)

    # Identify integrated and single-domain variants
    integrated_mask = np.array(
        ["integrated" in l.lower() for l in labels]
    )
    single_mask = np.array(
        ["single" in l.lower() for l in labels]
    )
    if not single_mask.any():
        # Fallback: all non-integrated variants count as "single-domain"
        single_mask = ~integrated_mask

    colors = ["steelblue" if x else "gray" for x in integrated_mask]
    best_single = float(np.nanmin(means[single_mask])) \
        if single_mask.any() else np.nan

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(labels, means, yerr=sds, capsize=3, color=colors)
    if np.isfinite(best_single):
        ax.axhline(best_single, color="red", linestyle="--",
                   label=f"Best single-domain = {best_single:.4f}")
    ax.set_ylabel("RMSE (mean +/- SD over 5 seeds)")
    ax.set_title("E7 feature-set comparison (within-university split)")
    ax.tick_params(axis="x", rotation=60, labelsize=8)
    ax.legend()
    fig.tight_layout()
    save(fig, "fig11_rq6_comparison.jpg")


# ============================================================================
# fig12: robustness
# ============================================================================
def fig12():
    e8 = load_summary("E8")
    if e8 is None:
        return
    rmse_m, rmse_s, _ = metric_series(e8, "rmse")
    if rmse_m is None:
        print("  skip fig12: no rmse column")
        return
    labels = (e8["axis"].astype(str) + " " +
              e8["level"].astype(str)).tolist()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(labels, rmse_m.tolist(), yerr=rmse_s.tolist(),
           capsize=3, color="steelblue")
    ax.set_ylabel("RMSE (mean +/- SD)")
    ax.set_title("E8 robustness")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    save(fig, "fig12_robustness.jpg")


# ============================================================================
# fig13: ablation
# ============================================================================
def fig13():
    e9 = load_summary("E9")
    if e9 is None:
        return
    dm, ds, _ = metric_series(e9, "delta_rmse")
    if dm is None:
        dm, ds, _ = metric_series(e9, "rmse")
    if dm is None:
        print("  skip fig13: no delta_rmse column")
        return
    labels = e9["ablation"].astype(str).tolist()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(labels, dm.tolist(), yerr=ds.tolist(),
           capsize=3, color="darkorange")
    ax.set_ylabel("Delta RMSE (mean +/- SD)")
    ax.set_title("E9 ablation")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    save(fig, "fig13_ablation.jpg")


# ============================================================================
# fig14: bootstrap CIs (renames estimate -> mean)
# ============================================================================
def fig14():
    """
    Bootstrap 95% confidence intervals for the primary metric of each
    experiment, drawn as 6 panels (3 rows x 2 cols), one per experiment.

    Reads: results/statistical_tests/all_confidence_intervals.csv
    Writes: figures/fig14_confidence_intervals.jpg
    """
    f = Path("results/statistical_tests/all_confidence_intervals.csv")
    if not f.exists():
        print("  skip fig14: no all_confidence_intervals.csv")
        return
    df = pd.read_csv(f)
    if df.empty:
        print("  skip fig14: empty CI file")
        return

    # Normalize column names
    if "estimate" in df.columns and "mean" not in df.columns:
        df = df.rename(columns={"estimate": "mean"})

    print(f"  fig14 loaded {len(df)} CI rows")

    # Primary metric per experiment (matches manuscript Tables 5-9, 11)
    PRIMARY = {
        "E1": "r2",       # E1 primary metric
        "E2": "f1",       # E2 primary metric
        "E3": "pr_auc",   # E3 primary metric
        "E4": "f1",       # E4 primary metric
        "E5": "f1",       # E5 primary metric
        "E7": "rmse",     # E7 primary metric
    }
    LABEL = {
        "r2":     "R\u00b2",
        "f1":     "F1",
        "pr_auc": "PR-AUC",
        "rmse":   "RMSE",
    }
    # Fallback aliases for metric column matching
    ALIAS = {
        "r2":     ["r2", "r_squared", "r2_score"],
        "f1":     ["f1", "f1_score"],
        "pr_auc": ["pr_auc", "prauc", "auprc", "precision_recall_auc"],
        "rmse":   ["rmse", "root_mean_squared_error"],
    }

    def pick_rows(sub, target):
        """Filter sub-DataFrame to rows matching target metric under aliases."""
        if sub.empty:
            return sub
        mcol = sub["metric"].astype(str).str.lower()
        for alias in ALIAS.get(target, [target]):
            mask = mcol.str.contains(alias, na=False)
            if mask.any():
                return sub[mask]
        return sub.iloc[0:0]

    # Filter to primary split
    if "level" in df.columns:
        prim = df[df["level"].astype(str).str.lower() == "primary"]
        if not prim.empty:
            df = prim

    # Order panels by experiment
    EXPERIMENTS = ["E1", "E2", "E3", "E4", "E5", "E7"]

    # Debug: show available metrics per experiment
    print("  Available metrics per experiment:")
    for exp in EXPERIMENTS:
        if exp in df["experiment"].unique():
            metrics = sorted(df[df["experiment"] == exp]["metric"]
                             .astype(str).unique())
            print(f"    {exp}: {metrics}")

    fig, axes = plt.subplots(3, 2, figsize=(13, 11))
    axes = axes.flatten()

    for ax, exp in zip(axes, EXPERIMENTS):
        exp_df = df[df["experiment"] == exp]
        if exp_df.empty:
            ax.set_title(f"{exp} (no data)")
            ax.axis("off")
            continue

        target = PRIMARY[exp]
        filtered = pick_rows(exp_df, target)
        if filtered.empty:
            ax.set_title(f"{exp} (no {target} CI)")
            ax.axis("off")
            continue

        # Aggregate per model (in case multiple variants/splits per model)
        agg = filtered.groupby("model", as_index=False).agg({
            "mean":    "mean",
            "ci_low":  "min",
            "ci_high": "max",
        })

        # Sort: ascending for RMSE (lower better), descending for others
        ascending = (target == "rmse")
        agg = agg.sort_values("mean", ascending=ascending)

        models = agg["model"].astype(str).tolist()
        means = pd.to_numeric(agg["mean"], errors="coerce").to_numpy(dtype=float)
        lo    = pd.to_numeric(agg["ci_low"], errors="coerce").to_numpy(dtype=float)
        hi    = pd.to_numeric(agg["ci_high"], errors="coerce").to_numpy(dtype=float)

        y = np.arange(len(models))
        ax.errorbar(means, y,
                    xerr=[means - lo, hi - means],
                    fmt="o", color="steelblue", ecolor="gray",
                    capsize=4, markersize=6)

        ax.set_yticks(y)
        ax.set_yticklabels([DISPLAY_NAMES.get(x, x) for x in models])
        ax.set_xlabel(f"{LABEL[target]} (95% bootstrap CI)")
        ax.set_title(f"{exp} \u2014 {LABEL[target]} (primary split)")
        ax.grid(True, axis="x", alpha=0.3)

    fig.tight_layout()
    save(fig, "fig14_confidence_intervals.jpg")


# ============================================================================
# fig15: multi-seed stability
# ============================================================================
def fig15():
    frames = []
    for folder in METRICS.glob("E7_*"):
        p = folder / "aggregate_metrics.csv"
        if not p.exists():
            continue
        seed = find_seed(folder)
        if seed is None:
            continue
        try:
            df = pd.read_csv(p)
        except Exception:
            continue
        df["_seed"] = seed
        frames.append(df)

    if not frames:
        print("  skip fig15: no E7 per-seed files with seed metadata")
        return

    all7 = pd.concat(frames, ignore_index=True)

    if "split" in all7.columns:
        prim = all7[all7["split"] == "primary"]
        if not prim.empty:
            all7 = prim

    if "variant" in all7.columns:
        integ = all7[all7["variant"].astype(str)
                     .str.contains("integrated", case=False, na=False)]
        if not integ.empty:
            all7 = integ

    rmse_col = pick_col(all7, "rmse_mean", "rmse")
    if rmse_col is None:
        print("  skip fig15: no rmse column")
        return

    fig, ax = plt.subplots(figsize=(7, 4))
    labeled = False
    if "model" in all7.columns and all7["model"].notna().any():
        for model, g in all7.groupby("model"):
            g = g.sort_values("_seed")
            vals = pd.to_numeric(g[rmse_col], errors="coerce")
            if vals.notna().sum() >= 1:
                ax.plot(g["_seed"], vals, "o-", label=str(model))
                labeled = True
    else:
        g = all7.sort_values("_seed")
        vals = pd.to_numeric(g[rmse_col], errors="coerce")
        ax.plot(g["_seed"], vals, "o-", label="integrated")
        labeled = True

    ax.set_xlabel("Seed")
    ax.set_ylabel("RMSE")
    ax.set_title("Multi-seed stability (E7 integrated)")
    if labeled:
        ax.legend()
    fig.tight_layout()
    save(fig, "fig15_seed_variation.jpg")


# ============================================================================
# fig16: decision support (auto-detect closeness column)
# ============================================================================
def fig16():
    # Prefer lightweight seed 42 for reproducibility
    source = None
    for d in sorted(METRICS.glob("E7_*lightweight*"), reverse=True):
        if find_seed(d) == 42 and (d / "recommendations.csv").exists():
            source = d
            break
    if source is None:
        for d in sorted(METRICS.glob("E7_*"), reverse=True):
            if (d / "recommendations.csv").exists():
                source = d
                break
    if source is None:
        print("  skip fig16: no recommendations.csv")
        return

    df = pd.read_csv(source / "recommendations.csv")
    if df.empty:
        print("  skip fig16: recommendations.csv is empty")
        return

    # Auto-detect closeness column
    closeness_candidates = [
        "closeness", "topsis_closeness", "closeness_score",
        "closeness_coefficient", "topsis_score", "combined_score",
        "score", "ci",
    ]
    closeness_col = None
    for c in closeness_candidates:
        if c in df.columns:
            closeness_col = c
            break
    if closeness_col is None:
        nums = [c for c in df.columns
                if pd.api.types.is_numeric_dtype(df[c])]
        if nums:
            closeness_col = nums[0]
    if closeness_col is None:
        print(f"  skip fig16: no closeness column. Have "
              f"{list(df.columns)}")
        return

    # Auto-detect university / decision columns
    univ_col = None
    for c in ["university_id", "university", "id"]:
        if c in df.columns:
            univ_col = c
            break
    if univ_col is None:
        univ_col = df.columns[0]

    dec_col = None
    for c in ["recommended_decision", "decision", "recommendation"]:
        if c in df.columns:
            dec_col = c
            break

    # Aggregate if multiple rows per university
    if df[univ_col].duplicated().any():
        agg_dict = {closeness_col: "mean"}
        if dec_col is not None:
            agg_dict[dec_col] = lambda s: (s.dropna().mode().iloc[0]
                                           if not s.dropna().empty else "")
        df = (df.groupby(univ_col, as_index=False)
                .agg(**{closeness_col: (closeness_col, "mean"),
                        **({dec_col: (dec_col, agg_dict[dec_col])}
                           if dec_col else {})}))

    df = df.sort_values(closeness_col)

    fig, ax = plt.subplots(figsize=(9, 4))
    bars = ax.barh(df[univ_col].astype(str),
                   pd.to_numeric(df[closeness_col], errors="coerce"),
                   color="steelblue")
    if dec_col is not None:
        for bar, rec in zip(bars, df[dec_col].astype(str)):
            w = bar.get_width()
            if np.isfinite(w):
                ax.text(w + 0.01, bar.get_y() + bar.get_height() / 2,
                        rec, va="center", fontsize=9)

    ax.set_xlabel(f"{closeness_col} (higher is better)")
    ax.set_title("E7 decision-support output (policy-constrained)")
    try:
        mx = float(pd.to_numeric(df[closeness_col], errors="coerce").max())
        ax.set_xlim(0, mx * 1.15 if np.isfinite(mx) else 1.05)
    except Exception:
        pass
    fig.tight_layout()
    save(fig, "fig16_decision_support.jpg")


# ============================================================================
def main():
    global PROFILE
    args = sys.argv[1:]
    for i, a in enumerate(args):
        if a == "--profile" and i + 1 < len(args):
            PROFILE = args[i + 1]
        elif a.startswith("--profile="):
            PROFILE = a.split("=", 1)[1]

    print(f"Profile = {PROFILE}")
    fig06()
    fig07()
    fig08()
    fig09()
    fig10()
    fig11()
    fig12()
    fig13()
    fig14()
    fig15()
    fig16()
    print("Done. fig01-03 are architecture diagrams (unchanged).")


if __name__ == "__main__":
    main()