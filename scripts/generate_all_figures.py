"""
generate_all_figures.py  (v2)
=============================

Generates all 15 manuscript figures as PNG at 600 DPI.

v2 changes
----------
* Output directory defaults to <repo-root>/figures/, matching the manuscript's
  \\includegraphics{figures/figXX_*.png} references.
* All input/output paths default to <repo-root>-relative absolute paths, so the
  script works whether invoked as `python scripts/generate_all_figures.py` from
  the repo root or `python generate_all_figures.py` from anywhere.
* Every figure function prints SKIPPED rather than crashing when its input CSV
  is absent, so the pipeline still runs end-to-end on partial results.
* A final verification step checks that all 15 PNG files exist and prints a
  summary.

Usage
-----
    python scripts/generate_all_figures.py
    python scripts/generate_all_figures.py --output-dir figures
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ── repo-root anchored default paths ─────────────────────────────────────
REPO_ROOT = Path(__file__).resolve().parents[1]

DPI = 600
COLORS = {
    "primary":   "#1f4e79",
    "secondary": "#2e75b6",
    "accent":    "#c55a11",
    "success":   "#548235",
    "warning":   "#bf9000",
    "danger":    "#c00000",
    "neutral":   "#7f7f7f",
    "seq": ["#1f4e79", "#2e75b6", "#5b9bd5", "#9dc3e6", "#c55a11",
            "#ed7d31", "#f4b183", "#548235", "#a9d18e", "#bf9000"],
}

EXPECTED_FIGURES = [
    "fig01_system_architecture",
    "fig02_dataset_generation_architecture",
    "fig03_blockchain_architecture",
    "fig04_dataset_distributions",
    "fig05_correlation_matrix",
    "fig06_model_comparison",
    "fig07_anomaly_detection",
    "fig08_retention_analysis",
    "fig09_defi_calibration",
    "fig10_shap_summary",
    "fig11_rq6_comparison",
    "fig12_robustness",
    "fig13_ablation",
    "fig14_confidence_intervals",
    "fig15_decision_support",
]


def setup_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 10,
        "legend.fontsize": 9,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "lines.linewidth": 1.5,
    })
    try:
        plt.style.use("seaborn-v0_8-whitegrid")
    except OSError:
        pass


def save(fig: plt.Figure, name: str, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.png"
    fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  wrote {path.name}")
    return path


def skip(name: str, reason: str) -> None:
    print(f"  SKIPPED {name}: {reason}")


def find_latest(results_root: Path, prefix: str) -> Path | None:
    if not results_root.is_dir():
        return None
    dirs = [
        d for d in results_root.glob(f"{prefix}_*")
        if d.is_dir() and (d / "run_metadata.json").is_file()
    ]
    if not dirs:
        return None
    return max(dirs, key=lambda d: (d / "run_metadata.json").stat().st_mtime)


# ===========================================================================
# Figs 1-3: schematics
# ===========================================================================

def fig01_system_architecture(out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(14, 10))
    ax.set_xlim(0, 12); ax.set_ylim(0, 10); ax.axis("off")
    ax.set_title("IPUBID-Syn System Architecture", fontsize=14, pad=20)
    layers = [
        (8.0, "Data Layer", ["7 synthetic CSV components", "Schema-first column contract",
                              "SeedSequence child seed per dataset"], COLORS["primary"]),
        (6.0, "Blockchain Layer", ["SHA-256 transaction chain", "Merkle root per block",
                                    "Ledger + integrity validator"], COLORS["secondary"]),
        (4.0, "Analytics Layer", ["Marketing / Tokenomics / DeFi",
                                   "Descriptive + association tests",
                                   "Per-domain aggregations"], COLORS["accent"]),
        (2.0, "ML + XAI Layer", ["Feature engineering + leakage detection",
                                   "Model factories + evaluation",
                                   "SHAP / permutation / PDP"], COLORS["success"]),
        (0.0, "Decision Support", ["Canonical recommendation rule",
                                    "TOPSIS / MCDA ranking",
                                    "Budget optimization"], COLORS["warning"]),
    ]
    for y, title, items, color in layers:
        ax.add_patch(mpatches.FancyBboxPatch(
            (0.5, y), 11.0, 1.6, boxstyle="round,pad=0.05",
            ec=color, fc=color, alpha=0.15, lw=2,
        ))
        ax.text(0.7, y + 1.2, title, fontsize=12, fontweight="bold", color=color)
        for i, item in enumerate(items):
            ax.text(2.0, y + 0.9 - i * 0.35, f"\u2022 {item}", fontsize=9)
    for y_from, y_to in [(7.8, 7.7), (5.8, 5.7), (3.8, 3.7), (1.8, 1.7)]:
        ax.annotate("", xy=(6.0, y_to), xytext=(6.0, y_from),
                    arrowprops=dict(arrowstyle="->", color="black", lw=1.5))
    save(fig, "fig01_system_architecture", out_dir)


def fig02_dataset_pipeline(out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(14, 10))
    ax.set_xlim(0, 14); ax.set_ylim(0, 8); ax.axis("off")
    ax.set_title("Dataset Generation Pipeline", fontsize=14, pad=15)
    steps = [("Universities", 0.5, 6.5), ("Students", 3.5, 6.5),
             ("Marketing", 6.5, 6.5), ("Blockchain", 9.5, 6.5),
             ("Token", 6.5, 4.0), ("DeFi", 9.5, 4.0),
             ("Decisions", 3.5, 1.5)]
    for name, x, y in steps:
        ax.add_patch(mpatches.FancyBboxPatch(
            (x, y), 2.4, 1.0, boxstyle="round,pad=0.05",
            ec=COLORS["primary"], fc=COLORS["secondary"], alpha=0.75, lw=1.5,
        ))
        ax.text(x + 1.2, y + 0.5, name, fontsize=10, ha="center", va="center",
                fontweight="bold", color="white")
    deps = [
        ((1.7, 6.5), (4.7, 6.5)), ((1.7, 6.5), (7.7, 6.5)),
        ((4.7, 6.5), (10.7, 6.5)), ((4.7, 6.5), (10.7, 4.0)),
        ((7.7, 6.5), (7.7, 5.0)), ((10.7, 6.5), (7.7, 5.0)),
        ((7.7, 4.0), (4.7, 2.5)), ((10.7, 4.0), (4.7, 2.5)),
        ((10.7, 6.5), (4.7, 2.5)),
    ]
    for (x1, y1), (x2, y2) in deps:
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="->", color="gray", lw=1, alpha=0.6))
    ax.text(7.0, 0.3, "Referential integrity enforced by construction",
            fontsize=9, ha="center", style="italic", color="gray")
    save(fig, "fig02_dataset_generation_architecture", out_dir)


def fig03_blockchain_architecture(out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.set_xlim(0, 12); ax.set_ylim(0, 6); ax.axis("off")
    ax.set_title("Blockchain Ledger Structure", fontsize=14, pad=15)
    for i in range(4):
        x = 0.5 + i * 2.9
        ax.add_patch(mpatches.FancyBboxPatch(
            (x, 2.5), 2.4, 2.0, boxstyle="round,pad=0.05",
            ec=COLORS["primary"], fc=COLORS["secondary"], alpha=0.15, lw=1.5,
        ))
        ax.text(x + 1.2, 4.1, f"Block {i}", fontsize=11, ha="center", fontweight="bold")
        ax.text(x + 1.2, 3.7, "header_hash", fontsize=8, ha="center", color="gray")
        ax.text(x + 1.2, 3.4, "merkle_root", fontsize=8, ha="center", color="gray")
        ax.text(x + 1.2, 3.1, "~250 txs", fontsize=8, ha="center", color="gray")
        if i < 3:
            ax.annotate("", xy=(x + 2.9, 3.5), xytext=(x + 2.5, 3.5),
                        arrowprops=dict(arrowstyle="->", color=COLORS["primary"], lw=1.5))
    ax.text(6.0, 1.3, "tx_n.prev_hash = tx_{n-1}.hash",
            fontsize=10, ha="center", family="monospace")
    ax.text(6.0, 0.8, "tx.hash = SHA-256(prev_hash || canonical_payload)",
            fontsize=10, ha="center", family="monospace")
    ax.text(6.0, 0.3, "Hashed floats rounded to 6 dp; timestamps preserved at ns precision",
            fontsize=9, ha="center", style="italic", color="gray")
    save(fig, "fig03_blockchain_architecture", out_dir)


# ===========================================================================
# Figs 4-5: data
# ===========================================================================

def fig04_dataset_distributions(data_dir: Path, out_dir: Path) -> None:
    try:
        students = pd.read_csv(data_dir / "students.csv")
        marketing = pd.read_csv(data_dir / "marketing_campaigns.csv")
        blockchain = pd.read_csv(data_dir / "blockchain_transactions.csv")
        defi = pd.read_csv(data_dir / "defi_transactions.csv")
    except FileNotFoundError as e:
        return skip("fig04", f"missing source CSV: {e}")
    panels = [
        ("students.engagement", students["engagement_score"].astype(float), COLORS["primary"]),
        ("students.loyalty", students["loyalty_score"].astype(float), COLORS["secondary"]),
        ("marketing.conv_rate", marketing["conversion_rate"].astype(float), COLORS["accent"]),
        ("marketing.roi", marketing["campaign_roi"].astype(float), COLORS["success"]),
        ("blockchain.log10(amt)", np.log10(blockchain["transaction_amount"].astype(float).clip(lower=1)), COLORS["warning"]),
        ("defi.log10(amt)", np.log10(defi["transaction_amount"].astype(float).clip(lower=1)), COLORS["danger"]),
        ("defi.liquidity", defi["liquidity_score"].astype(float), COLORS["neutral"]),
        ("defi.volatility", defi["volatility_index"].astype(float), COLORS["primary"]),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(12, 6))
    axes = axes.flatten()
    for ax, (name, series, color) in zip(axes, panels):
        clean = series.dropna().to_numpy()
        if clean.size > 0:
            ax.hist(clean, bins=40, color=color, alpha=0.75, edgecolor="white")
        ax.set_title(name, fontsize=10)
        ax.set_ylabel("count")
        ax.grid(True, alpha=0.3)
    fig.suptitle("IPUBID-Syn Dataset Distributions", fontsize=13, y=1.02)
    fig.tight_layout()
    save(fig, "fig04_dataset_distributions", out_dir)


def fig05_correlation_matrix(data_dir: Path, out_dir: Path) -> None:
    try:
        df = pd.read_csv(data_dir / "students.csv")
    except FileNotFoundError as e:
        return skip("fig05", f"missing source CSV: {e}")
    numeric = df.select_dtypes(include="number")
    corr = numeric.corr().to_numpy()
    labels = list(numeric.columns)
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_title("Correlation Matrix (students.csv)", fontsize=13)
    fig.colorbar(im, ax=ax, label="Pearson r")
    fig.tight_layout()
    save(fig, "fig05_correlation_matrix", out_dir)


# ===========================================================================
# Figs 6-15: model/result figures
# ===========================================================================

def _read_aggregate(results_root: Path, prefix: str) -> pd.DataFrame | None:
    d = find_latest(results_root, prefix)
    if d is None:
        return None
    p = d / "aggregate_metrics.csv"
    if not p.is_file():
        return None
    return pd.read_csv(p)


def fig06_model_comparison(results_root: Path, out_dir: Path) -> None:
    e1 = _read_aggregate(results_root, "E1")
    e2 = _read_aggregate(results_root, "E2")
    e5 = _read_aggregate(results_root, "E5")
    fig, axes = plt.subplots(1, 3, figsize=(15, 6))
    panels = [
        (e1, "r2_mean", "E1 — $R^2$ (primary)", COLORS["primary"]),
        (e2, "f1_mean", "E2 — F1 (primary)", COLORS["secondary"]),
        (e5, "f1_mean", "E5 — F1 (primary)", COLORS["accent"]),
    ]
    for ax, (df, col, title, color) in zip(axes, panels):
        if df is None or col not in df.columns:
            ax.axis("off"); ax.set_title(f"{title}\n(no data)"); continue
        d = df[df["split"] == "primary"] if "split" in df.columns else df
        d = d.dropna(subset=[col]).sort_values(col)
        colors = [color if i % 2 == 0 else COLORS["neutral"] for i in range(len(d))]
        ax.barh(d["model"], d[col], color=colors, edgecolor="black", linewidth=0.5)
        for i, (m, v) in enumerate(zip(d["model"], d[col])):
            ax.text(v, i, f" {v:.3f}", va="center", fontsize=8)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel(col.replace("_mean", "").replace("_", " "))
        ax.grid(True, axis="x", alpha=0.3)
    fig.suptitle("Model Performance Comparison (E1, E2, E5)", fontsize=13, y=1.02)
    fig.tight_layout()
    save(fig, "fig06_model_comparison", out_dir)


def fig07_anomaly_detection(results_root: Path, out_dir: Path) -> None:
    df = _read_aggregate(results_root, "E3")
    if df is None or "pr_auc_mean" not in df.columns:
        return skip("fig07", "no E3 aggregate_metrics.csv")
    d = df[df["split"] == "primary"] if "split" in df.columns else df
    d = d.dropna(subset=["pr_auc_mean"]).sort_values("pr_auc_mean")
    fig, axes = plt.subplots(1, 2, figsize=(12, 6), sharey=True)
    axes[0].barh(d["model"], d["pr_auc_mean"],
                 color=COLORS["primary"], edgecolor="black", linewidth=0.5)
    axes[0].set_title("PR-AUC"); axes[0].set_xlabel("PR-AUC")
    for i, v in enumerate(d["pr_auc_mean"]):
        axes[0].text(v, i, f" {v:.3f}", va="center", fontsize=9)
    if "recall_at_k_mean" in d.columns:
        axes[1].barh(d["model"], d["recall_at_k_mean"],
                     color=COLORS["accent"], edgecolor="black", linewidth=0.5)
        axes[1].set_title("recall@k"); axes[1].set_xlabel("recall@k")
        for i, v in enumerate(d["recall_at_k_mean"]):
            axes[1].text(v, i, f" {v:.3f}", va="center", fontsize=9)
    else:
        axes[1].axis("off")
    axes[0].grid(True, axis="x", alpha=0.3)
    axes[1].grid(True, axis="x", alpha=0.3)
    fig.suptitle("E3 — Blockchain Anomaly Detection", fontsize=13, y=1.02)
    fig.tight_layout()
    save(fig, "fig07_anomaly_detection", out_dir)


def fig08_retention_analysis(results_root: Path, out_dir: Path) -> None:
    d = find_latest(results_root, "E4")
    if d is None:
        return skip("fig08", "no E4 dir")
    assoc_path = d / "retention_association.json"
    if not assoc_path.is_file():
        return skip("fig08", "no retention_association.json")
    with open(assoc_path) as f:
        assoc = json.load(f)
    a = assoc.get("association", assoc)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    part = float(a.get("retention_rate_participants", np.nan))
    non = float(a.get("retention_rate_non_participants", np.nan))
    axes[0].bar(["Participants", "Non-participants"], [part, non],
                color=[COLORS["success"], COLORS["danger"]],
                edgecolor="black", linewidth=0.5)
    for i, v in enumerate([part, non]):
        if np.isfinite(v):
            axes[0].text(i, v, f" {v:.3f}", ha="center", va="bottom", fontsize=10)
    axes[0].set_ylabel("retention rate")
    axes[0].set_title("Retention by token participation")
    axes[0].grid(True, axis="y", alpha=0.3)
    axes[1].axis("off")
    lines = [
        f"Chi-square    = {a.get('chi2_stat', np.nan):.4f}",
        f"  p-value     = {a.get('chi2_pvalue', np.nan):.3g}",
        f"  dof         = {a.get('chi2_dof', 0)}",
        "",
        f"Spearman rho  = {a.get('spearman_rho', np.nan):.4f}",
        f"  p-value     = {a.get('spearman_pvalue', np.nan):.3g}",
        "",
        f"n students    = {a.get('n_students', 0)}",
        f"n participants= {a.get('n_participants', 0)}",
    ]
    axes[1].text(0.05, 0.95, "\n".join(lines), fontsize=11, va="top", family="monospace")
    axes[1].set_title("Association statistics")
    fig.suptitle("E4 — Token participation and retention", fontsize=13, y=1.02)
    fig.tight_layout()
    save(fig, "fig08_retention_analysis", out_dir)


def fig09_defi_calibration(results_root: Path, out_dir: Path) -> None:
    d = find_latest(results_root, "E5")
    if d is None:
        return skip("fig09", "no E5 dir")
    calib_path = d / "calibration_table.csv"
    if not calib_path.is_file():
        return skip("fig09", "no calibration_table.csv")
    df = pd.read_csv(calib_path).dropna(subset=["mean_predicted", "observed_rate"])
    if df.empty:
        return skip("fig09", "empty calibration_table")
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.plot([0, 1], [0, 1], "--", color="gray", lw=1, label="perfect calibration")
    if "model" in df.columns:
        for model, sub in df.groupby("model"):
            sub = sub.sort_values("mean_predicted")
            ax.plot(sub["mean_predicted"], sub["observed_rate"],
                    marker="o", lw=2, label=str(model))
    else:
        sub = df.sort_values("mean_predicted")
        ax.plot(sub["mean_predicted"], sub["observed_rate"], marker="o", lw=2)
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed positive rate")
    ax.set_title("E5 — Calibration")
    ax.legend(loc="lower right", frameon=True)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    save(fig, "fig09_defi_calibration", out_dir)


def fig10_shap_summary(results_root: Path, out_dir: Path) -> None:
    d = find_latest(results_root, "E6")
    if d is None:
        return skip("fig10", "no E6 dir")
    summary_path = d / "explained_models.csv"
    if not summary_path.is_file():
        return skip("fig10", "no explained_models.csv")
    summary = pd.read_csv(summary_path)
    ok = summary[summary["status"] == "OK"] if "status" in summary.columns else summary
    chosen = []
    for src in ok["source_experiment"].unique():
        cand = ok[ok["source_experiment"] == src]
        chosen.append(cand.iloc[0])
    if not chosen:
        return skip("fig10", "no OK models")
    fig, axes = plt.subplots(1, len(chosen), figsize=(5 * len(chosen), 6))
    if len(chosen) == 1:
        axes = [axes]
    for ax, row in zip(axes, chosen):
        src = row["source_experiment"]
        model_name = Path(row["model_file"]).stem
        sv_path = d / src / model_name / "shap_values.csv"
        if not sv_path.is_file():
            ax.axis("off"); ax.set_title(f"{src}\n(no shap_values.csv)")
            continue
        sv = pd.read_csv(sv_path, index_col=0)
        mean_abs = sv.abs().mean(axis=0).sort_values(ascending=False).head(10)
        ax.barh(mean_abs.index[::-1], mean_abs.values[::-1],
                color=COLORS["primary"], edgecolor="black", linewidth=0.5)
        ax.set_title(f"{src}\n{model_name}", fontsize=10)
        ax.set_xlabel("mean |SHAP|")
        ax.grid(True, axis="x", alpha=0.3)
    fig.suptitle("E6 — SHAP Feature Importance", fontsize=13, y=1.02)
    fig.tight_layout()
    save(fig, "fig10_shap_summary", out_dir)


def fig11_rq6_comparison(results_root: Path, out_dir: Path) -> None:
    df = _read_aggregate(results_root, "E7")
    if df is None or "rmse_mean" not in df.columns:
        return skip("fig11", "no E7 aggregate_metrics.csv")
    d = df[df["split"] == "primary"] if "split" in df.columns else df
    per_variant = (d.groupby("variant")
                     .agg(rmse=("rmse_mean", "min"),
                          kind=("variant_kind", "first"))
                     .reset_index().sort_values("rmse", ascending=False))
    colors = [COLORS["success"] if k == "integrated" else COLORS["neutral"]
              for k in per_variant["kind"]]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(per_variant["variant"], per_variant["rmse"],
            color=colors, edgecolor="black", linewidth=0.5)
    for i, (name, v) in enumerate(zip(per_variant["variant"], per_variant["rmse"])):
        ax.text(v, i, f" {v:.4f}", va="center", fontsize=9)
    best_single = per_variant[per_variant["kind"] == "single"]["rmse"].min()
    if np.isfinite(best_single):
        ax.axvline(best_single, color="black", linestyle="--", lw=1,
                   label=f"best single-domain ({best_single:.4f})")
        ax.legend(loc="lower right")
    ax.set_xlabel("RMSE (lower is better)")
    ax.set_title("E7 — RQ6: Integrated vs. single-domain")
    ax.grid(True, axis="x", alpha=0.3)
    fig.tight_layout()
    save(fig, "fig11_rq6_comparison", out_dir)


def fig12_robustness(results_root: Path, out_dir: Path) -> None:
    d = find_latest(results_root, "E8")
    if d is None:
        return skip("fig12", "no E8 dir")
    p = d / "robustness_aggregated.csv"
    if not p.is_file():
        return skip("fig12", "no robustness_aggregated.csv")
    df = pd.read_csv(p)
    axes_names = sorted(df["axis"].unique())
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.flatten()
    for ax, axis_name in zip(axes, axes_names):
        sub = df[df["axis"] == axis_name].sort_values("level")
        yerr = sub.get("rmse_std", pd.Series(0, index=sub.index)).fillna(0)
        ax.errorbar(sub["level"], sub["rmse_mean"], yerr=yerr,
                    marker="o", lw=2, capsize=4,
                    color=COLORS["primary"], markerfacecolor=COLORS["accent"],
                    markeredgecolor="black")
        ax.set_title(axis_name.replace("_", " ").title())
        ax.set_xlabel("perturbation level")
        ax.set_ylabel("RMSE")
        ax.grid(True, alpha=0.3)
    for ax in axes[len(axes_names):]:
        ax.axis("off")
    fig.suptitle("E8 — Robustness Under Perturbation", fontsize=13, y=1.02)
    fig.tight_layout()
    save(fig, "fig12_robustness", out_dir)


def fig13_ablation(results_root: Path, out_dir: Path) -> None:
    d = find_latest(results_root, "E9")
    if d is None:
        return skip("fig13", "no E9 dir")
    p = d / "ablation_aggregated.csv"
    if not p.is_file():
        return skip("fig13", "no ablation_aggregated.csv")
    df = pd.read_csv(p)
    df = df[df["ablation"] != "baseline_all_features"].dropna(subset=["delta_rmse_mean"])
    df = df.sort_values("delta_rmse_mean")
    colors = [COLORS["danger"] if v > 0 else COLORS["success"]
              for v in df["delta_rmse_mean"]]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(df["ablation"], df["delta_rmse_mean"],
            color=colors, edgecolor="black", linewidth=0.5)
    for i, v in enumerate(df["delta_rmse_mean"]):
        ax.text(v, i, f" {v:+.4f}", va="center", fontsize=9)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Δ RMSE vs. baseline (positive = removal hurt)")
    ax.set_title("E9 — Feature Group Ablation")
    ax.grid(True, axis="x", alpha=0.3)
    fig.tight_layout()
    save(fig, "fig13_ablation", out_dir)


def fig14_confidence_intervals(stats_dir: Path, out_dir: Path) -> None:
    p = stats_dir / "all_confidence_intervals.csv"
    if not p.is_file():
        return skip("fig14", "no all_confidence_intervals.csv")
    df = pd.read_csv(p)
    if df.empty:
        return skip("fig14", "empty CI table")
    metric_priority = ["f1", "r2", "roc_auc"]
    def pick_metric(group):
        for m in metric_priority:
            hit = group[group["metric"].str.contains(m)]
            if not hit.empty:
                return hit
        return group.head(1)
    rows = [pick_metric(grp) for _, grp in df.groupby("experiment")]
    plot_df = pd.concat(rows, ignore_index=True).dropna(subset=["ci_low", "ci_high"])
    plot_df = plot_df.sort_values(["experiment", "estimate"])
    if plot_df.empty:
        return skip("fig14", "no plottable rows")
    labels = [f"{r['experiment']}:{r['model']}:{r['metric']}"
              for _, r in plot_df.iterrows()]
    y = np.arange(len(plot_df))
    fig, ax = plt.subplots(figsize=(10, max(6, 0.25 * len(plot_df))))
    ax.errorbar(plot_df["estimate"], y,
                xerr=[plot_df["estimate"] - plot_df["ci_low"],
                      plot_df["ci_high"] - plot_df["estimate"]],
                fmt="o", color=COLORS["primary"], ecolor=COLORS["secondary"],
                capsize=3, markersize=5)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=7)
    ax.set_xlabel("point estimate ± 95% CI")
    ax.set_title("Bootstrap Confidence Intervals (representative metric per model)")
    ax.grid(True, axis="x", alpha=0.3)
    fig.tight_layout()
    save(fig, "fig14_confidence_intervals", out_dir)


def fig15_decision_support(results_root: Path, out_dir: Path) -> None:
    d = find_latest(results_root, "E7")
    if d is None:
        return skip("fig15", "no E7 dir")
    p = d / "recommendations.csv"
    if not p.is_file():
        return skip("fig15", "no recommendations.csv")
    df = pd.read_csv(p).sort_values("topsis_rank").head(25)
    if df.empty:
        return skip("fig15", "empty recommendations")
    score_col = "topsis_closeness" if "topsis_closeness" in df.columns else "mean_performance_score"
    fig, ax = plt.subplots(figsize=(12, max(6, 0.3 * len(df))))
    y = np.arange(len(df))
    colors = [COLORS["seq"][i % len(COLORS["seq"])] for i in range(len(df))]
    ax.barh(y, df[score_col], color=colors, edgecolor="black", linewidth=0.5)
    ax.set_yticks(y)
    decision_col = "dominant_decision" if "dominant_decision" in df.columns else None
    if decision_col:
        labels = [f"{r['university_id']} ({str(r[decision_col]).replace('_', ' ')})"
                  for _, r in df.iterrows()]
    else:
        labels = [str(u) for u in df["university_id"]]
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel(score_col.replace("_", " "))
    ax.set_title("E7 — Decision Support: top-ranked universities")
    ax.grid(True, axis="x", alpha=0.3)
    fig.tight_layout()
    save(fig, "fig15_decision_support", out_dir)


# ===========================================================================
# Main
# ===========================================================================

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate all manuscript figures.")
    parser.add_argument("--data-dir", default=str(REPO_ROOT / "data/synthetic/lightweight"))
    parser.add_argument("--results-root", default=str(REPO_ROOT / "results/metrics"))
    parser.add_argument("--stats-dir", default=str(REPO_ROOT / "results/statistical_tests"))
    parser.add_argument("--output-dir", default=str(REPO_ROOT / "figures"),
                        help="Output directory (defaults to <repo>/figures/, "
                             "which is where manuscript.tex expects the PNGs).")
    args = parser.parse_args(argv)

    setup_style()
    data_dir = Path(args.data_dir)
    results_root = Path(args.results_root)
    stats_dir = Path(args.stats_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Output directory: {out_dir}")
    print(f"Data dir:         {data_dir}")
    print(f"Results root:     {results_root}")
    print(f"Stats dir:        {stats_dir}")
    print()

    print("Generating 15 manuscript figures...")
    # Schematics: always run
    fig01_system_architecture(out_dir)
    fig02_dataset_pipeline(out_dir)
    fig03_blockchain_architecture(out_dir)

    # Data figures: only if data dir exists
    if data_dir.is_dir():
        fig04_dataset_distributions(data_dir, out_dir)
        fig05_correlation_matrix(data_dir, out_dir)
    else:
        skip("fig04", f"{data_dir} not found")
        skip("fig05", f"{data_dir} not found")

    # Model figures: only if results exist
    if results_root.is_dir():
        fig06_model_comparison(results_root, out_dir)
        fig07_anomaly_detection(results_root, out_dir)
        fig08_retention_analysis(results_root, out_dir)
        fig09_defi_calibration(results_root, out_dir)
        fig10_shap_summary(results_root, out_dir)
        fig11_rq6_comparison(results_root, out_dir)
        fig12_robustness(results_root, out_dir)
        fig13_ablation(results_root, out_dir)
        fig15_decision_support(results_root, out_dir)
    else:
        for n in ("fig06", "fig07", "fig08", "fig09", "fig10",
                  "fig11", "fig12", "fig13", "fig15"):
            skip(n, f"{results_root} not found")

    # Statistical figure: only if stats dir exists
    if stats_dir.is_dir():
        fig14_confidence_intervals(stats_dir, out_dir)
    else:
        skip("fig14", f"{stats_dir} not found")

    # ---- verification ----------------------------------------------------
    print("\n" + "=" * 70)
    print("VERIFICATION")
    print("=" * 70)
    present = []
    missing = []
    for name in EXPECTED_FIGURES:
        p = out_dir / f"{name}.png"
        if p.is_file():
            size_kb = p.stat().st_size / 1024
            present.append((name, size_kb))
        else:
            missing.append(name)
    for name, kb in present:
        print(f"  OK   {name}.png  ({kb:.0f} KB)")
    for name in missing:
        print(f"  MISS {name}.png")
    print()
    print(f"{len(present)}/{len(EXPECTED_FIGURES)} figures present in {out_dir}")
    if missing:
        print(f"MISSING: {missing}")
        return 1
    print("All 15 manuscript figures present.")
    return 0


if __name__ == "__main__":
    sys.exit(main())