"""Model-level visualizations: Figs 6-9, 11, 12.

Figures 6 (model comparison), 11 (ablation), and 12 (robustness) read
existing experiment output CSVs and work today.

Figures 7 (ROC), 8 (PR), and 9 (confusion matrices) require per-fold
predicted probabilities or labels. E1-E5 currently do not save these.
The plotting functions are delivered and accept prediction DataFrames as
arguments; they will produce correct figures the moment the experiment
pipeline is patched to save per-fold predictions (a future change, not a
change to this module).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    auc,
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
)

from ..utils.config_loader import load_config
from ..utils.io_utils import read_csv
from ..utils.paths import ensure_dir

__all__ = [
    "plot_model_comparison",
    "plot_roc_curves",
    "plot_pr_curves",
    "plot_confusion_matrices",
    "plot_ablation_analysis",
    "plot_robustness_analysis",
]


def _load_vis_config() -> dict[str, Any]:
    return load_config("config/visualization_config.yaml")


def _apply_style(cfg: dict[str, Any]) -> None:
    glob = cfg.get("global", {})
    plt.rcParams.update({
        "font.family": glob.get("font_family", "DejaVu Sans"),
        "font.size": glob.get("font_size", 10),
        "axes.titlesize": glob.get("title_size", 12),
        "axes.labelsize": glob.get("label_size", 10),
        "legend.fontsize": glob.get("legend_size", 9),
        "xtick.labelsize": glob.get("tick_size", 9),
        "ytick.labelsize": glob.get("tick_size", 9),
        "lines.linewidth": glob.get("line_width", 1.5),
    })
    try:
        plt.style.use(glob.get("style", "seaborn-v0_8-whitegrid"))
    except OSError:
        pass


def _save_figure(fig: plt.Figure, name: str, output_dir: Path,
                 cfg: dict[str, Any]) -> list[Path]:
    glob = cfg.get("global", {})
    dpi = int(glob.get("dpi", 600))
    formats = list(glob.get("export_formats", ["png", "pdf", "svg"]))
    output_dir = ensure_dir(output_dir)
    written: list[Path] = []
    for fmt in formats:
        path = output_dir / f"{name}.{fmt}"
        fig.savefig(path, dpi=dpi, bbox_inches=glob.get("bbox_inches", "tight"),
                    transparent=bool(glob.get("transparent", False)))
        written.append(path)
    plt.close(fig)
    return written


# ---------------------------------------------------------------------------
# Fig 6 — model comparison (works today)
# ---------------------------------------------------------------------------

def plot_model_comparison(
    aggregate_csv: str | Path,
    output_dir: str | Path,
    *,
    metric_col: str = "f1_mean",
    split_filter: str | None = None,
    config: dict[str, Any] | None = None,
    title: str = "Model Comparison",
    fig_name: str = "fig06_model_performance_comparison",
) -> list[Path]:
    """Fig 6: horizontal bar chart of ``metric_col`` per model.

    Reads the ``aggregate_metrics.csv`` produced by any experiment.
    If ``split_filter`` is given, only that split's rows are used.
    """
    cfg = config if config is not None else _load_vis_config()
    _apply_style(cfg)

    df = read_csv(aggregate_csv)
    if split_filter is not None and "split" in df.columns:
        df = df[df["split"] == split_filter]
    if df.empty:
        raise ValueError(f"No rows after filter (split={split_filter}) in {aggregate_csv}.")
    if metric_col not in df.columns:
        raise KeyError(f"metric '{metric_col}' not in {aggregate_csv}")

    df = df.dropna(subset=[metric_col]).sort_values(metric_col)

    fig, ax = plt.subplots(figsize=cfg["figure_sizes"]["wide"])
    palette = cfg["palette"]
    colors = [palette["primary"] if i % 2 == 0 else palette["secondary"]
              for i in range(len(df))]
    ax.barh(df["model"], df[metric_col], color=colors, edgecolor="black", linewidth=0.5)

    for i, (m, v) in enumerate(zip(df["model"], df[metric_col])):
        ax.text(v, i, f" {v:.4f}", va="center", fontsize=9)

    ax.set_xlabel(metric_col.replace("_", " "))
    ax.set_title(title)
    ax.grid(True, axis="x", alpha=0.3)
    fig.tight_layout()
    return _save_figure(fig, fig_name, Path(output_dir), cfg)


# ---------------------------------------------------------------------------
# Figs 7-9 — require per-fold predictions (not currently saved)
# ---------------------------------------------------------------------------

def plot_roc_curves(
    predictions_by_model: dict[str, tuple[np.ndarray, np.ndarray]],
    output_dir: str | Path,
    *,
    config: dict[str, Any] | None = None,
    title: str = "ROC Curves",
    fig_name: str = "fig07_roc_curves",
) -> list[Path]:
    """Fig 7: ROC curves from ``{model_name: (y_true, y_prob)}``.

    Requires per-fold predictions. If the pipeline does not currently save
    predictions, the caller must supply them from a re-run that does.
    """
    cfg = config if config is not None else _load_vis_config()
    _apply_style(cfg)
    fig_cfg = cfg["figures"]["roc_curves"]

    fig, ax = plt.subplots(figsize=fig_cfg["size"])
    palette = cfg["palette"]["model_colors"]
    for model_name, (y_true, y_prob) in predictions_by_model.items():
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        roc_auc = auc(fpr, tpr)
        color = palette.get(model_name, cfg["palette"]["primary"])
        ax.plot(fpr, tpr, color=color, lw=2,
                label=f"{model_name} (AUC = {roc_auc:.3f})")

    ax.plot([0, 1], [0, 1], color="gray", lw=1, linestyle="--")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title)
    ax.legend(loc="lower right", frameon=True)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return _save_figure(fig, fig_name, Path(output_dir), cfg)


def plot_pr_curves(
    predictions_by_model: dict[str, tuple[np.ndarray, np.ndarray]],
    output_dir: str | Path,
    *,
    config: dict[str, Any] | None = None,
    title: str = "Precision-Recall Curves",
    fig_name: str = "fig08_precision_recall_curves",
) -> list[Path]:
    """Fig 8: PR curves from ``{model_name: (y_true, y_prob)}``."""
    cfg = config if config is not None else _load_vis_config()
    _apply_style(cfg)
    fig_cfg = cfg["figures"]["precision_recall_curves"]

    fig, ax = plt.subplots(figsize=fig_cfg["size"])
    palette = cfg["palette"]["model_colors"]
    for model_name, (y_true, y_prob) in predictions_by_model.items():
        precision, recall, _ = precision_recall_curve(y_true, y_prob)
        pr_auc = auc(recall, precision)
        color = palette.get(model_name, cfg["palette"]["primary"])
        ax.plot(recall, precision, color=color, lw=2,
                label=f"{model_name} (AP = {pr_auc:.3f})")

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(title)
    ax.legend(loc="best", frameon=True)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return _save_figure(fig, fig_name, Path(output_dir), cfg)


def plot_confusion_matrices(
    predictions_by_model: dict[str, tuple[np.ndarray, np.ndarray]],
    output_dir: str | Path,
    *,
    config: dict[str, Any] | None = None,
    fig_name: str = "fig09_confusion_matrices",
) -> list[Path]:
    """Fig 9: confusion matrices in a grid, one per model."""
    cfg = config if config is not None else _load_vis_config()
    _apply_style(cfg)
    fig_cfg = cfg["figures"]["confusion_matrices"]
    width, height = fig_cfg["size"]
    cmap = fig_cfg.get("cmap", "Blues")

    n_models = len(predictions_by_model)
    if n_models == 0:
        raise ValueError("predictions_by_model is empty.")
    n_cols = min(3, n_models)
    n_rows = (n_models + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(width, height))
    axes = np.atleast_1d(axes).flatten()

    for ax, (model_name, (y_true, y_prob)) in zip(axes, predictions_by_model.items()):
        y_pred = (np.asarray(y_prob) >= 0.5).astype(int)
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        im = ax.imshow(cm, cmap=cmap, aspect="auto")
        ax.set_title(model_name, fontsize=10)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["0", "1"])
        ax.set_yticklabels(["0", "1"])
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black",
                        fontsize=11)
        fig.colorbar(im, ax=ax, fraction=0.04)

    for ax in axes[n_models:]:
        ax.axis("off")

    fig.suptitle("Confusion Matrices", fontsize=14, y=1.02)
    fig.tight_layout()
    return _save_figure(fig, fig_name, Path(output_dir), cfg)


# ---------------------------------------------------------------------------
# Fig 11 — ablation (works today)
# ---------------------------------------------------------------------------

def plot_ablation_analysis(
    ablation_csv: str | Path,
    output_dir: str | Path,
    *,
    config: dict[str, Any] | None = None,
    fig_name: str = "fig11_ablation_analysis",
) -> list[Path]:
    """Fig 11: horizontal bar chart of delta_rmse_mean per ablation target.

    Reads ``ablation_aggregated.csv`` from E9. Excludes the ``baseline_all_features``
    row (delta=0 by definition).
    """
    cfg = config if config is not None else _load_vis_config()
    _apply_style(cfg)
    fig_cfg = cfg["figures"]["ablation_analysis"]

    df = read_csv(ablation_csv)
    if "delta_rmse_mean" not in df.columns:
        raise KeyError(f"ablation csv missing 'delta_rmse_mean': {ablation_csv}")
    if "ablation" not in df.columns:
        raise KeyError(f"ablation csv missing 'ablation' column: {ablation_csv}")

    df = df[df["ablation"] != "baseline_all_features"].dropna(subset=["delta_rmse_mean"])
    df = df.sort_values("delta_rmse_mean")

    fig, ax = plt.subplots(figsize=fig_cfg["size"])
    palette = cfg["palette"]
    colors = [palette["danger"] if v > 0 else palette["success"]
              for v in df["delta_rmse_mean"]]
    ax.barh(df["ablation"], df["delta_rmse_mean"], color=colors, edgecolor="black")

    for i, v in enumerate(df["delta_rmse_mean"]):
        ax.text(v, i, f" {v:+.4f}", va="center", fontsize=9)

    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Δ RMSE vs. baseline (positive = removing feature hurt)")
    ax.set_title("Feature Group Ablation")
    ax.grid(True, axis="x", alpha=0.3)
    fig.tight_layout()
    return _save_figure(fig, fig_name, Path(output_dir), cfg)


# ---------------------------------------------------------------------------
# Fig 12 — robustness (works today)
# ---------------------------------------------------------------------------

def plot_robustness_analysis(
    robustness_csv: str | Path,
    output_dir: str | Path,
    *,
    config: dict[str, Any] | None = None,
    fig_name: str = "fig12_robustness_analysis",
) -> list[Path]:
    """Fig 12: 2x2 grid of RMSE vs. perturbation level, one panel per axis.

    Reads ``robustness_aggregated.csv`` from E8.
    """
    cfg = config if config is not None else _load_vis_config()
    _apply_style(cfg)
    fig_cfg = cfg["figures"]["robustness_analysis"]
    width, height = fig_cfg["size"]

    df = read_csv(robustness_csv)
    for col in ("axis", "level", "rmse_mean"):
        if col not in df.columns:
            raise KeyError(f"robustness csv missing '{col}': {robustness_csv}")

    axes_names = sorted(df["axis"].unique())
    n = len(axes_names)
    n_cols = 2
    n_rows = (n + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(width, height))
    axes = np.atleast_1d(axes).flatten()

    palette = cfg["palette"]
    for ax, axis_name in zip(axes, axes_names):
        sub = df[df["axis"] == axis_name].sort_values("level")
        ax.errorbar(
            sub["level"], sub["rmse_mean"],
            yerr=sub.get("rmse_std", 0).fillna(0),
            marker="o", lw=2, capsize=4,
            color=palette["primary"], markerfacecolor=palette["accent"],
            markeredgecolor="black",
        )
        ax.set_title(axis_name.replace("_", " ").title())
        ax.set_xlabel("perturbation level")
        ax.set_ylabel("RMSE (mean ± std)")
        ax.grid(True, alpha=0.3)

    for ax in axes[n:]:
        ax.axis("off")

    fig.suptitle("Robustness Under Perturbation", fontsize=14, y=1.02)
    fig.tight_layout()
    return _save_figure(fig, fig_name, Path(output_dir), cfg)