#!/usr/bin/env python3
"""
aggregate_across_seeds.py - Corrected.

Fixes vs previous version:
  1. Raw per-run aggregate_metrics.csv columns are named <metric>_mean / <metric>_std
     (e.g. r2_mean), not <metric>. The aggregator now looks for both.
  2. Raw CSVs have a 'split' column ('primary', 'generalization', ...).
     New filter_split spec keeps only the split reported in the paper.
"""

import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

RESULTS = Path("results/metrics")
SUMMARY = Path("results/summary")
SUMMARY.mkdir(parents=True, exist_ok=True)

EXP_SPECS = {
    "E1": {"file": "aggregate_metrics.csv", "filter_split": "primary",
           "key": ["model"], "metrics": ["rmse", "mae", "r2", "spearman"]},
    "E2": {"file": "aggregate_metrics.csv", "filter_split": "primary",
           "key": ["model"], "metrics": ["f1", "roc_auc", "pr_auc", "brier"]},
    "E3": {"file": "aggregate_metrics.csv", "filter_split": "primary",
           "key": ["model"], "metrics": ["pr_auc", "recall_at_k"]},
    "E4": {"file": "aggregate_metrics.csv", "filter_split": "primary",
           "key": ["model"], "metrics": ["accuracy", "f1", "roc_auc", "brier"]},
    "E5": {"file": "aggregate_metrics.csv", "filter_split": "primary",
           "key": ["model"], "metrics": ["f1", "roc_auc", "pr_auc", "brier"]},
    "E6": {"file": "explained_models.csv", "key": ["model"], "metrics": []},
    "E7": {"file": "aggregate_metrics.csv", "filter_split": "primary",
           "key": ["variant", "model"], "metrics": ["rmse", "mae", "r2"]},
    "E8": {"file": "robustness_aggregated.csv", "key": ["axis", "level"],
           "metrics": ["rmse"]},
    "E9": {"file": "ablation_aggregated.csv", "key": ["ablation"],
           "metrics": ["delta_rmse"]},
}


def parse_exp(folder_name):
    for exp in EXP_SPECS:
        if folder_name.startswith(exp + "_"):
            return exp
    return None


def detect_seed(folder):
    p = folder / "seed.txt"
    if p.exists():
        try:
            return int(p.read_text().strip())
        except Exception:
            pass
    p = folder / "run_metadata.json"
    if p.exists():
        try:
            meta = json.loads(p.read_text())
            if "seed" in meta and meta["seed"] is not None:
                return int(meta["seed"])
        except Exception:
            pass
    m = re.search(r"seed(\d+)", folder.name)
    if m:
        return int(m.group(1))
    return None


def detect_profile(folder):
    p = folder / "run_metadata.json"
    if p.exists():
        try:
            meta = json.loads(p.read_text())
            if "profile" in meta and meta["profile"]:
                return meta["profile"]
        except Exception:
            pass
    for prof in ["lightweight", "standard"]:
        if prof in folder.name:
            return prof
    return "lightweight"


def find_metric_col(df, metric):
    """Find the metric column under any common naming convention."""
    for c in [f"{metric}_mean", metric,
              f"{metric}_primary_mean", f"{metric}_primary"]:
        if c in df.columns:
            return c
    return None


def collect():
    grouped = defaultdict(list)
    for folder in sorted(RESULTS.iterdir()):
        if not folder.is_dir():
            continue
        exp = parse_exp(folder.name)
        if exp is None:
            continue
        seed = detect_seed(folder)
        if seed is None:
            print(f"  skip {folder.name}: no seed found")
            continue
        spec = EXP_SPECS[exp]
        target = folder / spec["file"]
        if not target.exists():
            print(f"  skip {folder.name}: missing {spec['file']}")
            continue
        try:
            df = pd.read_csv(target)
        except Exception as e:
            print(f"  skip {folder.name}: {e}")
            continue
        if df.empty:
            continue

        split_filter = spec.get("filter_split")
        if split_filter and "split" in df.columns:
            n_before = len(df)
            filtered = df[df["split"] == split_filter].copy()
            if filtered.empty:
                print(f"  WARN {folder.name}: split=='{split_filter}' filtered "
                      f"all {n_before} rows; keeping all rows")
            else:
                df = filtered

        df["_seed"]    = seed
        df["_profile"] = detect_profile(folder)
        df["_folder"]  = folder.name
        grouped[(exp, df["_profile"].iloc[0])].append(df)
    return grouped


def aggregate_df(frames, spec):
    combined = pd.concat(frames, ignore_index=True)
    key_cols = [k for k in spec["key"] if k in combined.columns]
    if not key_cols:
        key_cols = [c for c in combined.columns
                    if not c.startswith("_") and c not in spec["metrics"]
                    and combined[c].dtype == object]
        if not key_cols:
            return combined, combined

    rows = []
    for keys, g in combined.groupby(key_cols, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = dict(zip(key_cols, keys))
        row["n_seeds"] = int(g["_seed"].nunique())
        row["seeds"]   = ",".join(str(int(s)) for s in
                                  sorted(g["_seed"].dropna().unique()))
        for m in spec["metrics"]:
            col = find_metric_col(g, m)
            if col is None:
                continue
            vals = pd.to_numeric(g[col], errors="coerce").dropna()
            if vals.empty:
                row[f"{m}_mean"] = np.nan
                row[f"{m}_sd"]   = np.nan
            else:
                row[f"{m}_mean"] = float(vals.mean())
                row[f"{m}_sd"]   = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
        rows.append(row)
    return combined, pd.DataFrame(rows)


def main():
    print("Scanning results/metrics/ ...")
    grouped = collect()
    print(f"Found {len(grouped)} (exp, profile) groups\n")

    coverage = {}
    for (exp, profile), frames in sorted(grouped.items()):
        spec = EXP_SPECS[exp]
        combined, summary = aggregate_df(frames, spec)
        out_path = SUMMARY / f"{exp}_{profile}.csv"
        summary.to_csv(out_path, index=False, float_format="%.4f")

        seeds = sorted(int(s) for s in combined["_seed"].dropna().unique())
        coverage[f"{exp}_{profile}"] = {
            "n_seeds": len(seeds),
            "seeds":   seeds,
            "n_folders": len(frames),
            "output":  str(out_path),
            "columns": summary.columns.tolist(),
        }
        print(f"wrote {out_path}  ({len(summary)} rows, seeds={seeds})")

    with open(SUMMARY / "seed_coverage.json", "w") as f:
        json.dump(coverage, f, indent=2)

    print("\n" + "=" * 72)
    print("Sanity check:")
    for key, c in sorted(coverage.items()):
        mark = "OK" if c["n_seeds"] == 5 else f"ONLY {c['n_seeds']}"
        metric_cols = [col for col in c["columns"] if col.endswith("_mean")]
        has_metrics = len(metric_cols) > 0
        mm = "METRICS OK" if has_metrics else "NO METRICS"
        print(f"  {key:25s} {c['n_seeds']:2d} seeds  {mark:8s}  {mm}")
    print("=" * 72)


if __name__ == "__main__":
    main()