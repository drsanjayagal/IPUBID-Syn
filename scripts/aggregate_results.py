#!/usr/bin/env python3
"""
aggregate_results.py
Computes mean +/- SD across seeds 42-46 from the per-seed metric CSVs
written by scripts/run_all_seeds.py, and writes summary tables to
results/summary/.

This is the fix for the reporting bug: the previous aggregation wrote the
reference-seed value to the summary instead of the across-seed mean.

Run:
    python scripts/aggregate_results.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

SEEDS = [42, 43, 44, 45, 46]
PROFILES = ["lightweight", "standard"]
EXPERIMENTS = ["E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8", "E9"]
METRICS_ROOT = Path("results/metrics")
SUMMARY_ROOT = Path("results/summary")


def load_exp(exp: str, profile: str) -> pd.DataFrame:
    frames = []
    for seed in SEEDS:
        f = METRICS_ROOT / f"{exp}_{profile}_seed{seed}" / "metrics.csv"
        if not f.exists():
            print(f"  missing {f}; skipping seed {seed}")
            continue
        df = pd.read_csv(f)
        df["seed"] = seed
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def summarize(df: pd.DataFrame, key_cols: list[str],
              metric_cols: list[str]) -> pd.DataFrame:
    if df.empty:
        return df
    rows = []
    for keys, g in df.groupby(key_cols, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = dict(zip(key_cols, keys))
        row["n_seeds"] = g["seed"].nunique()
        for m in metric_cols:
            if m not in g.columns:
                continue
            vals = pd.to_numeric(g[m], errors="coerce").dropna()
            if vals.empty:
                row[f"{m}_mean"] = np.nan
                row[f"{m}_sd"] = np.nan
            else:
                row[f"{m}_mean"] = float(vals.mean())
                row[f"{m}_sd"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    SUMMARY_ROOT.mkdir(parents=True, exist_ok=True)
    specs = {
        "E1": (["model"], ["rmse", "mae", "r2", "spearman"]),
        "E2": (["model"], ["f1", "roc_auc", "pr_auc", "brier"]),
        "E3": (["model"], ["pr_auc", "recall_at_k"]),
        "E4": (["model"], ["accuracy", "f1", "roc_auc", "brier"]),
        "E5": (["model"], ["f1", "roc_auc", "pr_auc", "brier"]),
        "E6": (["model"], ["shap_ok", "pdp_ok"]),
        "E7": (["variant"], ["rmse", "mae", "r2"]),
        "E8": (["axis", "level"], ["rmse"]),
        "E9": (["ablation"], ["delta_rmse"]),
    }
    for profile in PROFILES:
        for exp, (keys, metrics) in specs.items():
            df = load_exp(exp, profile)
            if df.empty:
                print(f"[{profile}] {exp}: no data")
                continue
            out = summarize(df, keys, metrics)
            path = SUMMARY_ROOT / f"{exp}_{profile}_summary.csv"
            out.to_csv(path, index=False, float_format="%.4f")
            print(f"wrote {path}  ({len(out)} rows)")

    # LOUO summary for E7 (only defined on the split column)
    for profile in PROFILES:
        df = load_exp("E7", profile)
        if df.empty or "split" not in df.columns:
            continue
        louo = df[df["split"] == "louo"]
        if louo.empty:
            continue
        out = summarize(louo, ["model"], ["rmse", "mae", "r2"])
        path = SUMMARY_ROOT / f"E7_{profile}_louo_summary.csv"
        out.to_csv(path, index=False, float_format="%.4f")
        print(f"wrote {path}  ({len(out)} rows)")


if __name__ == "__main__":
    main()