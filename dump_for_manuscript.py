#!/usr/bin/env python3
"""Dump everything needed to rewrite the manuscript."""
import json
from pathlib import Path
import pandas as pd

print("=" * 78)
print("PART 1 — SUMMARY CSVs (mean +/- SD over 5 seeds, primary split)")
print("=" * 78)
for exp in ["E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8", "E9"]:
    for profile in ["lightweight", "standard"]:
        p = Path(f"results/summary/{exp}_{profile}.csv")
        if p.exists():
            df = pd.read_csv(p)
            print(f"\n--- {exp}_{profile}.csv  ({len(df)} rows, {len(df.columns)} cols) ---")
            print(df.to_string(index=False))
        else:
            print(f"\n--- {exp}_{profile}.csv  MISSING ---")

print("\n" + "=" * 78)
print("PART 2 — E4 ASSOCIATION STATS PER SEED")
print("=" * 78)
for d in sorted(Path("results/metrics").glob("E4_*")):
    if "_archive" in str(d):
        continue
    f = d / "retention_association.json"
    if not f.exists():
        continue
    seed = None
    sf = d / "seed.txt"
    if sf.exists():
        try:
            seed = int(sf.read_text().strip())
        except Exception:
            pass
    profile = "standard" if "standard" in d.name else "lightweight"
    try:
        stats = json.loads(f.read_text())
        print(f"\n[{profile} seed={seed}]  {d.name}")
        for k, v in stats.items():
            print(f"  {k}: {v}")
    except Exception as e:
        print(f"  error reading {f}: {e}")

print("\n" + "=" * 78)
print("PART 3 — E7 LEAVE-ONE-UNIVERSITY-OUT (generalization split)")
print("=" * 78)
for profile in ["lightweight", "standard"]:
    frames = []
    for d in Path("results/metrics").glob(f"E7_*{profile}*"):
        if "_archive" in str(d):
            continue
        af = d / "aggregate_metrics.csv"
        if not af.exists():
            continue
        seed = None
        sf = d / "seed.txt"
        if sf.exists():
            try:
                seed = int(sf.read_text().strip())
            except Exception:
                pass
        if seed is None:
            continue
        try:
            df = pd.read_csv(af)
        except Exception:
            continue
        if "split" in df.columns:
            gen = df[df["split"] == "generalization"].copy()
            if not gen.empty:
                gen["_seed"] = seed
                frames.append(gen)
    if not frames:
        print(f"\n--- E7 {profile} LOUO: no generalization rows found ---")
        continue
    all_df = pd.concat(frames, ignore_index=True)
    rmse_col = "rmse_mean" if "rmse_mean" in all_df.columns else "rmse"
    r2_col = "r2_mean" if "r2_mean" in all_df.columns else "r2"
    key = [c for c in ["variant", "model"] if c in all_df.columns]
    summary = (all_df.groupby(key, dropna=False)
                      .agg(rmse_mean=(rmse_col, "mean"),
                           rmse_sd=(rmse_col, "std"),
                           r2_mean=(r2_col, "mean"),
                           r2_sd=(r2_col, "std"),
                           n_seeds=("_seed", "nunique"))
                      .reset_index()
                      .sort_values("rmse_mean"))
    print(f"\n--- E7 {profile} LOUO ---")
    print(summary.to_string(index=False))

print("\n" + "=" * 78)
print("PART 4 — STATISTICAL TESTS SUMMARY")
print("=" * 78)
for f in [Path("results/statistical_tests/summary.json"),
          Path("results/statistical_tests/paired_tests_summary.json"),
          Path("results/summary/seed_coverage.json")]:
    if f.exists():
        print(f"\n--- {f} ---")
        try:
            data = json.loads(f.read_text())
            print(json.dumps(data, indent=2)[:3000])
        except Exception as e:
            print(f"  error: {e}")
    else:
        print(f"\n--- {f}  MISSING ---")

print("\n" + "=" * 78)
print("PART 5 — FIGURE FILES")
print("=" * 78)
for f in sorted(Path("figures").glob("fig*.jpg")):
    print(f"  {f.name}  {f.stat().st_size:>8} bytes")

print("\n" + "=" * 78)
print("PART 6 — E5 CALIBRATION COLUMN HEADER (for fig09 fix)")
print("=" * 78)
for d in sorted(Path("results/metrics").glob("E5_*lightweight*")):
    f = d / "calibration_table.csv"
    if f.exists():
        print(f"\n{f}:")
        print(f.read_text().split("\n")[0])
        print(f.read_text().split("\n")[1] if len(f.read_text().split("\n")) > 1 else "")
        break

print("\n" + "=" * 78)
print("PART 7 — E7 RECOMMENDATIONS COLUMN HEADER (for fig16 fix)")
print("=" * 78)
for d in sorted(Path("results/metrics").glob("E7_*lightweight*")):
    f = d / "recommendations.csv"
    if f.exists():
        print(f"\n{f}:")
        lines = f.read_text().split("\n")
        print(lines[0])
        if len(lines) > 1:
            print(lines[1])
        break