"""Dataset-level visualizations: Figs 1-5.

Figures 1-3 are architecture schematics. They draw from a hardcoded
structure dictionary and do not read any data.

Figures 4-5 read actual dataset CSVs from ``data/synthetic/<profile>/``.
Their outputs reflect the properties of the specific dataset generated
with the specific seed used to produce that dataset. Reproducing the
figure requires the same seed and dataset profile.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..utils.config_loader import load_config
from ..utils.io_utils import read_csv
from ..utils.paths import ensure_dir

__all__ = [
    "plot_system_architecture",
    "plot_dataset_generation_architecture",
    "plot_blockchain_architecture",
    "plot_dataset_distributions",
    "plot_correlation_matrix",
    "plot_class_balance",
]


# ---------------------------------------------------------------------------
# Configuration + style + save helpers
# ---------------------------------------------------------------------------

def _load_vis_config() -> dict[str, Any]:
    """Load visualization_config.yaml from the project config directory."""
    return load_config("config/visualization_config.yaml")


def _apply_style(cfg: dict[str, Any]) -> None:
    """Apply matplotlib style from config. Safe to call multiple times."""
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
        "figure.autolayout": glob.get("tight_layout", True),
    })
    try:
        plt.style.use(glob.get("style", "seaborn-v0_8-whitegrid"))
    except OSError:
        pass


def _save_figure(
    fig: plt.Figure,
    name: str,
    output_dir: Path,
    cfg: dict[str, Any],
) -> list[Path]:
    """Save ``fig`` as PNG + PDF + SVG at the DPI from config.

    Returns the list of written file paths. Closes the figure.
    """
    glob = cfg.get("global", {})
    dpi = int(glob.get("dpi", 600))
    formats = list(glob.get("export_formats", ["png", "pdf", "svg"]))
    bbox_inches = glob.get("bbox_inches", "tight")
    transparent = bool(glob.get("transparent", False))

    output_dir = ensure_dir(output_dir)
    written: list[Path] = []
    for fmt in formats:
        path = output_dir / f"{name}.{fmt}"
        fig.savefig(path, dpi=dpi, bbox_inches=bbox_inches, transparent=transparent)
        written.append(path)
    plt.close(fig)
    return written


# ---------------------------------------------------------------------------
# Architecture diagrams (schematic — not data-driven)
# ---------------------------------------------------------------------------

def plot_system_architecture(
    output_dir: str | Path,
    *,
    config: dict[str, Any] | None = None,
) -> list[Path]:
    """Fig 1: high-level system architecture schematic."""
    cfg = config if config is not None else _load_vis_config()
    _apply_style(cfg)
    fig_cfg = cfg["figures"]["system_architecture"]
    width, height = fig_cfg["size"]

    fig, ax = plt.subplots(figsize=(width, height))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title("IPUBID-Syn System Architecture", fontsize=14, pad=20)

    palette = cfg["palette"]
    layers = [
        (8.0, "Data Layer", ["IPUBID-Syn Synthetic Data", "7 datasets (A-G)",
                              "Generator (universities → decisions)"], palette["primary"]),
        (6.0, "Blockchain Layer", ["SHA-256 hash chain", "Ledger + integrity validator",
                                   "Smart-contract type registry"], palette["secondary"]),
        (4.0, "Analytics Layer", ["Marketing / Tokenomics / DeFi", "Descriptive + association tests",
                                  "Per-domain aggregations"], palette["accent"]),
        (2.0, "ML + XAI Layer", ["Feature engineering + leakage detection",
                                 "Model factories + evaluation", "SHAP / permutation / PDP"],
         palette["success"]),
        (0.0, "Decision Support", ["Recommendation rule (shared with generator)",
                                   "TOPSIS / MCDA ranking", "Budget optimization"], palette["warning"]),
    ]

    for y, title, items, color in layers:
        rect = mpatches.FancyBboxPatch(
            (0.5, y), 11.0, 1.6,
            boxstyle="round,pad=0.05", ec=color, fc=color, alpha=0.15, lw=2,
        )
        ax.add_patch(rect)
        ax.text(0.7, y + 1.2, title, fontsize=12, fontweight="bold", color=color)
        for i, item in enumerate(items):
            ax.text(2.0, y + 0.9 - i * 0.35, f"• {item}", fontsize=9)

    # Inter-layer arrows
    for y_from, y_to in [(7.8, 7.7), (5.8, 5.7), (3.8, 3.7), (1.8, 1.7)]:
        ax.annotate("", xy=(6.0, y_to), xytext=(6.0, y_from),
                    arrowprops=dict(arrowstyle="→", color="black", lw=1.5))

    return _save_figure(fig, fig_cfg["filename"], Path(output_dir), cfg)


def plot_dataset_generation_architecture(
    output_dir: str | Path,
    *,
    config: dict[str, Any] | None = None,
) -> list[Path]:
    """Fig 2: dataset generation pipeline schematic."""
    cfg = config if config is not None else _load_vis_config()
    _apply_style(cfg)
    fig_cfg = cfg["figures"]["dataset_generation_architecture"]
    width, height = fig_cfg["size"]

    fig, ax = plt.subplots(figsize=(width, height))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 8)
    ax.axis("off")
    ax.set_title("Dataset Generation Pipeline", fontsize=14, pad=15)

    palette = cfg["palette"]
    steps = [
        ("universities", 0.5, 6.5),
        ("students", 3.5, 6.5),
        ("marketing", 6.5, 6.5),
        ("blockchain", 9.5, 6.5),
        ("token", 6.5, 4.0),
        ("defi", 9.5, 4.0),
        ("decisions", 3.5, 1.5),
    ]

    for name, x, y in steps:
        rect = mpatches.FancyBboxPatch(
            (x, y), 2.4, 1.0,
            boxstyle="round,pad=0.05", ec=palette["primary"], fc=palette["secondary"],
            alpha=0.7, lw=1.5,
        )
        ax.add_patch(rect)
        ax.text(x + 1.2, y + 0.5, name.capitalize(), fontsize=10, ha="center",
                va="center", fontweight="bold", color="white")

    deps = [
        ((1.7, 6.5), (4.7, 6.5)),
        ((1.7, 6.5), (7.7, 6.5)),
        ((4.7, 6.5), (10.7, 6.5)),
        ((4.7, 6.5), (10.7, 4.0)),
        ((7.7, 6.5), (7.7, 5.0)),
        ((10.7, 6.5), (7.7, 5.0)),
        ((7.7, 4.0), (4.7, 2.5)),
        ((10.7, 4.0), (4.7, 2.5)),
        ((10.7, 6.5), (4.7, 2.5)),
    ]
    for (x1, y1), (x2, y2) in deps:
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="→", color="gray", lw=1, alpha=0.6))

    ax.text(7.0, 0.3,
            "Each step consumes the output of earlier steps (referential integrity by construction)",
            fontsize=9, ha="center", style="italic", color="gray")

    return _save_figure(fig, fig_cfg["filename"], Path(output_dir), cfg)


def plot_blockchain_architecture(
    output_dir: str | Path,
    *,
    config: dict[str, Any] | None = None,
) -> list[Path]:
    """Fig 3: blockchain ledger schematic."""
    cfg = config if config is not None else _load_vis_config()
    _apply_style(cfg)
    fig_cfg = cfg["figures"]["blockchain_architecture"]
    width, height = fig_cfg["size"]

    fig, ax = plt.subplots(figsize=(width, height))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6)
    ax.axis("off")
    ax.set_title("Blockchain Ledger Structure", fontsize=14, pad=15)

    palette = cfg["palette"]
    for i in range(4):
        x = 0.5 + i * 2.9
        rect = mpatches.FancyBboxPatch(
            (x, 2.5), 2.4, 2.0,
            boxstyle="round,pad=0.05", ec=palette["primary"], fc=palette["secondary"],
            alpha=0.15, lw=1.5,
        )
        ax.add_patch(rect)
        ax.text(x + 1.2, 4.1, f"Block {i}", fontsize=11, ha="center", fontweight="bold")
        ax.text(x + 1.2, 3.7, f"n txs: {250 if i>0 else 'genesis'}", fontsize=8, ha="center")
        ax.text(x + 1.2, 3.4, "header_hash", fontsize=7, ha="center", color="gray")
        ax.text(x + 1.2, 3.1, "merkle_root", fontsize=7, ha="center", color="gray")
        if i < 3:
            ax.annotate("", xy=(x + 2.9, 3.5), xytext=(x + 2.5, 3.5),
                        arrowprops=dict(arrowstyle="→", color=palette["primary"], lw=1.5))

    ax.text(6.0, 1.3, "Transaction-level chain:  tx_n.prev_hash = tx_{n-1}.hash",
            fontsize=10, ha="center", family="monospace")
    ax.text(6.0, 0.8, "tx.hash = SHA-256(prev_hash || canonical_payload)",
            fontsize=10, ha="center", family="monospace")
    ax.text(6.0, 0.3, "Payload precision fixed at 6 decimal places to match CSV write format",
            fontsize=9, ha="center", style="italic", color="gray")

    return _save_figure(fig, fig_cfg["filename"], Path(output_dir), cfg)


# ---------------------------------------------------------------------------
# Data figures (read from actual CSVs)
# ---------------------------------------------------------------------------

def plot_dataset_distributions(
    data_dir: str | Path,
    output_dir: str | Path,
    *,
    config: dict[str, Any] | None = None,
) -> list[Path]:
    """Fig 4: grid of histograms for key numeric columns in the synthetic data."""
    cfg = config if config is not None else _load_vis_config()
    _apply_style(cfg)
    fig_cfg = cfg["figures"]["dataset_distribution"]

    data_path = Path(data_dir)
    students = read_csv(data_path / "students.csv")
    marketing = read_csv(data_path / "marketing_campaigns.csv")
    blockchain = read_csv(data_path / "blockchain_transactions.csv")
    defi = read_csv(data_path / "defi_transactions.csv")

    panels = [
        ("students.engagement_score", students["engagement_score"].astype("Float64").astype(float),
         cfg["palette"]["primary"]),
        ("students.loyalty_score", students["loyalty_score"].astype("Float64").astype(float),
         cfg["palette"]["secondary"]),
        ("marketing.conversion_rate", marketing["conversion_rate"].astype("Float64").astype(float),
         cfg["palette"]["accent"]),
        ("marketing.campaign_roi", marketing["campaign_roi"].astype("Float64").astype(float),
         cfg["palette"]["success"]),
        ("blockchain.log10(amount)", np.log10(blockchain["transaction_amount"].astype(float).clip(lower=1)),
         cfg["palette"]["warning"]),
        ("defi.transaction_amount (log10)",
         np.log10(defi["transaction_amount"].astype(float).clip(lower=1)),
         cfg["palette"]["danger"]),
        ("defi.liquidity_score", defi["liquidity_score"].astype(float),
         cfg["palette"]["neutral"]),
        ("defi.volatility_index", defi["volatility_index"].astype(float),
         cfg["palette"]["primary"]),
    ]

    width, height = fig_cfg["size"]
    fig, axes = plt.subplots(2, 4, figsize=(width, height))
    axes = axes.flatten()
    for ax, (name, series, color) in zip(axes, panels):
        clean = series.dropna()
        if len(clean) > 0:
            ax.hist(clean.to_numpy(), bins=40, color=color, alpha=0.75, edgecolor="white")
        ax.set_title(name, fontsize=10)
        ax.set_ylabel("count")
        ax.grid(True, alpha=0.3)
    fig.suptitle("IPUBID-Syn Dataset Distributions", fontsize=14, y=1.02)
    fig.tight_layout()
    return _save_figure(fig, fig_cfg["filename"], Path(output_dir), cfg)


def plot_correlation_matrix(
    data_dir: str | Path,
    output_dir: str | Path,
    *,
    config: dict[str, Any] | None = None,
    source_file: str = "students.csv",
    numeric_only: bool = True,
) -> list[Path]:
    """Fig 5: correlation matrix for numeric columns of ``source_file``."""
    cfg = config if config is not None else _load_vis_config()
    _apply_style(cfg)
    fig_cfg = cfg["figures"]["correlation_matrix"]

    df = read_csv(Path(data_dir) / source_file)
    if numeric_only:
        numeric = df.select_dtypes(include="number").columns.tolist()
        df = df[numeric]
    if df.shape[1] < 2:
        raise ValueError(
            f"Not enough numeric columns in {source_file} for correlation matrix."
        )

    corr = df.corr(numeric_only=True).to_numpy()
    labels = list(df.columns)

    width, height = fig_cfg["size"]
    fig, ax = plt.subplots(figsize=(width, height))
    im = ax.imshow(corr, cmap=fig_cfg.get("cmap", "RdBu_r"),
                   vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    ax.set_title(f"Correlation Matrix ({source_file})", fontsize=14)

    if fig_cfg.get("annotate", False):
        for i in range(len(labels)):
            for j in range(len(labels)):
                val = corr[i, j]
                if not np.isnan(val):
                    color = "white" if abs(val) > 0.5 else "black"
                    ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                            fontsize=8, color=color)

    fig.colorbar(im, ax=ax, label="Pearson r")
    fig.tight_layout()
    return _save_figure(fig, f"{fig_cfg['filename']}_{Path(source_file).stem}",
                        Path(output_dir), cfg)


def plot_class_balance(
    data_dir: str | Path,
    output_dir: str | Path,
    *,
    config: dict[str, Any] | None = None,
) -> list[Path]:
    """Fig (supplementary): class balance for every binary target in the dataset."""
    cfg = config if config is not None else _load_vis_config()
    _apply_style(cfg)

    data_path = Path(data_dir)
    targets = []

    try:
        mc = read_csv(data_path / "marketing_campaigns.csv")
        conv = mc["converted"].astype("Float64").astype(float)
        targets.append(("marketing.converted",
                        int((conv >= 0.5).sum()), int((conv < 0.5).sum())))
    except FileNotFoundError:
        pass

    try:
        bc = read_csv(data_path / "blockchain_transactions.csv")
        anom = bc["is_anomaly"].astype("Float64").astype(float)
        targets.append(("blockchain.is_anomaly",
                        int((anom >= 0.5).sum()), int((anom < 0.5).sum())))
    except FileNotFoundError:
        pass

    try:
        dfi = read_csv(data_path / "defi_transactions.csv")
        risk = dfi["financial_risk_label"].astype("Float64").astype(float)
        targets.append(("defi.financial_risk_label",
                        int((risk >= 0.5).sum()), int((risk < 0.5).sum())))
    except FileNotFoundError:
        pass

    if not targets:
        raise FileNotFoundError(
            f"No class-imbalance targets found under {data_path}."
        )

    fig, ax = plt.subplots(figsize=cfg["figure_sizes"]["wide"])
    labels = [t[0] for t in targets]
    pos = [t[1] for t in targets]
    neg = [t[2] for t in targets]
    x = np.arange(len(labels))

    ax.barh(x - 0.2, pos, height=0.4, label="positive", color=cfg["palette"]["danger"])
    ax.barh(x + 0.2, neg, height=0.4, label="negative", color=cfg["palette"]["primary"])
    ax.set_yticks(x)
    ax.set_yticklabels(labels)
    ax.set_xlabel("count")
    ax.set_title("Class Balance Across Binary Targets")
    ax.legend()
    ax.grid(True, axis="x", alpha=0.3)

    for i, (p, n) in enumerate(zip(pos, neg)):
        rate = p / max(p + n, 1) * 100
        ax.text(max(p, n) * 1.02, i, f"{rate:.1f}% pos", va="center", fontsize=9)

    fig.tight_layout()
    return _save_figure(fig, "class_balance", Path(output_dir), cfg)