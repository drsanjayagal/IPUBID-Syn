"""
export_manuscript_values.py  (v2)
=================================

Reads the latest output of each IPUBID-Syn experiment and emits a complete
\newcommand block that replaces every \TBD in manuscript.tex.

Usage
-----
    python scripts/export_manuscript_values.py
    python scripts/export_manuscript_values.py --out manuscript_values.tex

v2 changes vs v1:
  - latest() now requires run_metadata.json instead of fold_metrics.csv,
    because E6/E8/E9 do not produce fold_metrics.csv.
  - p-values below 0.001 are printed in scientific notation.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd


def latest(results_root: Path, prefix: str) -> Path | None:
    """Return the most recently-modified E<N>_* directory containing a
    run_metadata.json (written by every experiment on success)."""
    if not results_root.is_dir():
        return None
    dirs = [
        d for d in results_root.glob(f"{prefix}_*")
        if d.is_dir() and (d / "run_metadata.json").is_file()
    ]
    if not dirs:
        return None
    return max(dirs, key=lambda d: (d / "run_metadata.json").stat().st_mtime)


def read_csv_or_none(p: Path) -> pd.DataFrame | None:
    return pd.read_csv(p) if p.is_file() else None


def read_json_or_none(p: Path) -> dict | None:
    if not p.is_file():
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def fmt(x: Any, *, pval: bool = False) -> str:
    """Format a numeric value; p-values below 0.001 use scientific notation."""
    if x is None:
        return "??"
    try:
        f = float(x)
    except (TypeError, ValueError):
        return str(x)
    if pd.isna(f):
        return "??"
    if pval and 0 < f < 0.001:
        return f"{f:.2e}"
    return f"{f:.4f}"


def cell(df: pd.DataFrame | None, model: str, col: str,
         split: str = "primary", *, pval: bool = False) -> str:
    """Pick a single numeric cell; return "??" if anything is missing."""
    if df is None or col not in df.columns:
        return "??"
    sub = df
    if "split" in df.columns and split is not None:
        sub = sub[sub["split"] == split]
    if "model" in df.columns:
        sub = sub[sub["model"] == model]
    if sub.empty:
        return "??"
    return fmt(sub.iloc[0][col], pval=pval)


def json_num(obj: dict | None, *path: str, pval: bool = False) -> str:
    cur: Any = obj
    for key in path:
        if not isinstance(cur, dict) or key not in cur:
            return "??"
        cur = cur[key]
    return fmt(cur, pval=pval)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-root", default="results/metrics")
    ap.add_argument("--stats-dir", default="results/statistical_tests")
    ap.add_argument("--data-dir", default="data/synthetic/lightweight")
    ap.add_argument("--out", default="manuscript_values.tex")
    args = ap.parse_args(argv)

    R = Path(args.results_root)
    S = Path(args.stats_dir)
    D = Path(args.data_dir)

    e1d = latest(R, "E1"); e2d = latest(R, "E2"); e3d = latest(R, "E3")
    e4d = latest(R, "E4"); e5d = latest(R, "E5"); e6d = latest(R, "E6")
    e7d = latest(R, "E7"); e8d = latest(R, "E8"); e9d = latest(R, "E9")

    e1_agg = read_csv_or_none(e1d / "aggregate_metrics.csv") if e1d else None
    e2_agg = read_csv_or_none(e2d / "aggregate_metrics.csv") if e2d else None
    e3_agg = read_csv_or_none(e3d / "aggregate_metrics.csv") if e3d else None
    e4_agg = read_csv_or_none(e4d / "aggregate_metrics.csv") if e4d else None
    e4_assoc = read_json_or_none(e4d / "retention_association.json") if e4d else None
    e5_agg = read_csv_or_none(e5d / "aggregate_metrics.csv") if e5d else None
    e6_manifest = read_csv_or_none(e6d / "explained_models.csv") if e6d else None
    e7_agg = read_csv_or_none(e7d / "aggregate_metrics.csv") if e7d else None
    e7_meta = read_json_or_none(e7d / "run_metadata.json") if e7d else None
    e8_agg = read_csv_or_none(e8d / "robustness_aggregated.csv") if e8d else None
    e9_agg = read_csv_or_none(e9d / "ablation_aggregated.csv") if e9d else None
    all_ci = read_csv_or_none(S / "all_confidence_intervals.csv")
    all_paired = read_csv_or_none(S / "all_paired_tests.csv")
    manifest = read_json_or_none(D / "dataset_manifest.json")

    def find_model(df: pd.DataFrame | None, partial: str) -> str:
        if df is None or "model" not in df.columns:
            return partial
        hit = [m for m in df["model"].unique() if partial in str(m)]
        return hit[0] if hit else partial

    lines: list[str] = ["% AUTO-GENERATED manuscript_values.tex (v2)", ""]
    report: list[str] = []

    def emit(name: str, value: str) -> None:
        lines.append(f"\\newcommand{{\\{name}}}{{{value}}}")
        report.append(f"  {name:32s} = {value}")

    # ── E1
    m_rf = find_model(e1_agg, "random_forest_regressor")
    m_gb = find_model(e1_agg, "gradient_boosting_regressor")
    m_lr = find_model(e1_agg, "linear_regression")
    m_xg = find_model(e1_agg, "xgboost_regressor")
    emit("EoneRFr",    cell(e1_agg, m_rf, "r2_mean"))
    emit("EoneRFrmse", cell(e1_agg, m_rf, "rmse_mean"))
    emit("EoneRFsp",   cell(e1_agg, m_rf, "spearman_mean"))
    emit("EoneGBr",    cell(e1_agg, m_gb, "r2_mean"))
    emit("EoneGBrmse", cell(e1_agg, m_gb, "rmse_mean"))
    emit("EoneLRr",    cell(e1_agg, m_lr, "r2_mean"))
    emit("EoneXGBr",   cell(e1_agg, m_xg, "r2_mean"))

    # ── E2
    m_rf2 = find_model(e2_agg, "random_forest")
    m_lgb = find_model(e2_agg, "lightgbm")
    m_svm = find_model(e2_agg, "svm")
    emit("EtwoRFRfone",    cell(e2_agg, m_rf2, "f1_mean"))
    emit("EtwoRFRrocauc",  cell(e2_agg, m_rf2, "roc_auc_mean"))
    emit("EtwoRFRprauc",   cell(e2_agg, m_rf2, "pr_auc_mean"))
    emit("EtwoLGBMfone",   cell(e2_agg, m_lgb, "f1_mean"))
    emit("EtwoLGBMrocauc", cell(e2_agg, m_lgb, "roc_auc_mean"))
    emit("EtwoLGBMprauc",  cell(e2_agg, m_lgb, "pr_auc_mean"))
    emit("EtwoSVMfone",    cell(e2_agg, m_svm, "f1_mean"))
    if e2d is not None:
        fm2 = read_csv_or_none(e2d / "fold_metrics.csv")
        if fm2 is not None and "test_positive_rate" in fm2.columns:
            emit("EtwoPosRate", f"{float(fm2['test_positive_rate'].mean()) * 100:.2f}")
        else:
            emit("EtwoPosRate", "??")
    else:
        emit("EtwoPosRate", "??")

    # ── E3
    m_if  = find_model(e3_agg, "isolation_forest")
    m_rf3 = find_model(e3_agg, "random_forest")
    m_xg3 = find_model(e3_agg, "xgboost")
    emit("EthreeIFprauc",  cell(e3_agg, m_if, "pr_auc_mean"))
    emit("EthreeIFratk",   cell(e3_agg, m_if, "recall_at_k_mean"))
    emit("EthreeRFprauc",  cell(e3_agg, m_rf3, "pr_auc_mean"))
    emit("EthreeRFratk",   cell(e3_agg, m_rf3, "recall_at_k_mean"))
    emit("EthreeXGBprauc", cell(e3_agg, m_xg3, "pr_auc_mean"))

    # ── E4
    m_rf4 = find_model(e4_agg, "random_forest")
    m_lr4 = find_model(e4_agg, "logistic_regression")
    emit("EfourRFfone",   cell(e4_agg, m_rf4, "f1_mean"))
    emit("EfourLRfone",   cell(e4_agg, m_lr4, "f1_mean"))
    emit("EfourLRrocauc", cell(e4_agg, m_lr4, "roc_auc_mean"))
    if e4_assoc:
        a = e4_assoc.get("association", e4_assoc)
        emit("EfourChisq",     json_num(a, "chi2_stat"))
        emit("EfourChisqp",    json_num(a, "chi2_pvalue", pval=True))
        emit("EfourSpearman",  json_num(a, "spearman_rho"))
        emit("EfourSpearmanp", json_num(a, "spearman_pvalue", pval=True))
        emit("EfourRetPart",   json_num(a, "retention_rate_participants"))
        emit("EfourRetNon",    json_num(a, "retention_rate_non_participants"))
    else:
        for n in ("EfourChisq", "EfourChisqp", "EfourSpearman",
                  "EfourSpearmanp", "EfourRetPart", "EfourRetNon"):
            emit(n, "??")

    # ── E5
    m_rule = find_model(e5_agg, "rule_based")
    m_rf5  = find_model(e5_agg, "random_forest")
    m_xg5  = find_model(e5_agg, "xgboost")
    emit("EfiveRFRfone",    cell(e5_agg, m_rf5, "f1_mean"))
    emit("EfiveRFRrocauc",  cell(e5_agg, m_rf5, "roc_auc_mean"))
    emit("EfiveRFRprauc",   cell(e5_agg, m_rf5, "pr_auc_mean"))
    emit("EfiveRulefone",   cell(e5_agg, m_rule, "f1_mean"))
    emit("EfiveRulerocauc", cell(e5_agg, m_rule, "roc_auc_mean"))
    emit("EfiveXGBfone",    cell(e5_agg, m_xg5, "f1_mean"))

    # ── E6 (uses explained_models.csv, not fold_metrics)
    if e6_manifest is not None:
        n_ok   = int((e6_manifest["status"] == "OK").sum()) if "status" in e6_manifest.columns else 0
        n_shap = int(e6_manifest["shap_ran"].sum()) if "shap_ran" in e6_manifest.columns else 0
        n_pdp  = int(e6_manifest["pdp_ran"].sum())  if "pdp_ran"  in e6_manifest.columns else 0
        emit("EsixNModels", str(n_ok))
        emit("EsixNShap",   str(n_shap))
        emit("EsixNPdp",    str(n_pdp))
    else:
        emit("EsixNModels", "??"); emit("EsixNShap", "??"); emit("EsixNPdp", "??")

    # ── E7
    if e7_meta and "rq6_detail" in e7_meta:
        d = e7_meta["rq6_detail"]
        emit("EsevenIntegratedRmse", fmt(d.get("best_integrated_rmse")))
        emit("EsevenSingleRmse",     fmt(d.get("best_single_domain_rmse")))
        emit("EsevenImprovement",    fmt(d.get("improvement_pct")))
        emit("EsevenRqSix", "True" if e7_meta.get("rq6_supported") else "False")
    else:
        emit("EsevenIntegratedRmse", "??"); emit("EsevenSingleRmse", "??")
        emit("EsevenImprovement", "??");    emit("EsevenRqSix", "??")
    if e7_agg is not None and {"r2_mean", "rmse_mean"}.issubset(e7_agg.columns):
        sub = e7_agg[e7_agg.get("variant_kind") == "integrated"] if "variant_kind" in e7_agg.columns else e7_agg
        if not sub.empty:
            best = sub.sort_values("rmse_mean").iloc[0]
            emit("EsevenIntegratedR", fmt(best["r2_mean"]))
        else:
            emit("EsevenIntegratedR", "??")
    else:
        emit("EsevenIntegratedR", "??")

    # ── E8 (uses robustness_aggregated.csv)
    def e8_val(axis: str, level: float, col: str = "rmse_mean") -> str:
        if e8_agg is None or "axis" not in e8_agg.columns:
            return "??"
        sub = e8_agg[(e8_agg["axis"] == axis) & ((e8_agg["level"] - level).abs() < 1e-6)]
        if sub.empty or col not in sub.columns:
            return "??"
        return fmt(sub.iloc[0][col])
    emit("EeightNoiseBase", e8_val("noise_injection", 0.0))
    emit("EeightNoiseHigh", e8_val("noise_injection", 0.20))
    emit("EeightSubFull",   e8_val("subsampling", 1.0))
    emit("EeightSubHalf",   e8_val("subsampling", 0.5))
    emit("EeightShiftHigh", e8_val("distribution_shift", 0.30))

    # ── E9 (uses ablation_aggregated.csv)
    if e9_agg is not None and "delta_rmse_mean" in e9_agg.columns:
        nonbase = e9_agg[e9_agg["ablation"] != "baseline_all_features"].dropna(subset=["delta_rmse_mean"])
        if not nonbase.empty:
            top = nonbase.sort_values("delta_rmse_mean", ascending=False).iloc[0]
            emit("EnineTopFeature", str(top["ablation"]).replace("_", "\\_"))
            emit("EnineTopDelta",   fmt(top["delta_rmse_mean"]))
            emit("EnineBaseline",   fmt(top["baseline_rmse_mean"]))
        else:
            for n in ("EnineTopFeature", "EnineTopDelta", "EnineBaseline"):
                emit(n, "??")
    else:
        for n in ("EnineTopFeature", "EnineTopDelta", "EnineBaseline"):
            emit(n, "??")

    # ── Statistical
    emit("StatNCIrows",      str(len(all_ci)) if all_ci is not None else "??")
    emit("StatNPairedTests", str(len(all_paired)) if all_paired is not None else "??")
    if all_paired is not None and "reject_holm" in all_paired.columns:
        emit("StatNSigHolm", str(int(all_paired["reject_holm"].astype(bool).sum())))
    else:
        emit("StatNSigHolm", "??")

    # ── Dataset manifest
    if manifest and "datasets" in manifest:
        ds = manifest["datasets"]
        def row_count(name: str) -> str:
            return str(int(ds.get(name, {}).get("row_count", 0))) if name in ds else "??"
        emit("DataNUniversities", row_count("universities"))
        emit("DataNStudents",     row_count("students"))
        emit("DataNMarketing",    row_count("marketing_campaigns"))
        emit("DataNBlockchain",   row_count("blockchain_transactions"))
        emit("DataNToken",        row_count("token_transactions"))
        emit("DataNDefi",         row_count("defi_transactions"))
        emit("DataNDecisions",    row_count("institutional_decisions"))
    else:
        for n in ("DataNUniversities", "DataNStudents", "DataNMarketing",
                  "DataNBlockchain", "DataNToken", "DataNDefi", "DataNDecisions"):
            emit(n, "??")

    out_path = Path(args.out)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {out_path.resolve()}")
    print(f"Lines: {sum(1 for l in lines if l.startswith(chr(92)))}")
    print("\nResolved values:")
    for line in report:
        print(line)
    print()
    unresolved = [r for r in report if "= ??" in r]
    if unresolved:
        print(f"WARNING: {len(unresolved)} values unresolved (see list above).")
        return 1
    print("ALL VALUES RESOLVED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())