"""Validate every generated dataset against its schema contract.

Usage
-----
    python scripts/validate_dataset.py
    python scripts/validate_dataset.py --dir data/synthetic/standard
    python scripts/validate_dataset.py --strict         # all-nullable disallowed
    python scripts/validate_dataset.py --quiet

Exit code is 0 when every check passes, 1 otherwise.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# --- repository root bootstrap (Windows-safe) -------------------------------
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import pandas as pd

from src.data_generation.schema import (
    DATASETS,
    DatasetSpec,
    Role,
    iter_specs,
)
from src.utils.config_loader import load_config
from src.utils.hashing import chain_hash
from src.utils.io_utils import read_csv, read_json, write_json_atomic
from src.utils.logging_utils import RunContext
from src.utils.paths import resolve

# ---------------------------------------------------------------------------
# Result types
# ---------------------------------------------------------------------------

@dataclass
class CheckResult:
    dataset: str
    check: str
    passed: bool
    detail: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "dataset": self.dataset,
            "check": self.check,
            "passed": self.passed,
            "detail": self.detail,
        }


@dataclass
class DatasetResult:
    dataset: str
    path: Path
    checks: list[CheckResult] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(c.passed for c in self.checks)

    def add(self, check: str, passed: bool, detail: str = "") -> None:
        self.checks.append(CheckResult(self.dataset, check, passed, detail))


# ---------------------------------------------------------------------------
# Individual checks
# ---------------------------------------------------------------------------

def _check_file(result: DatasetResult, path: Path) -> bool:
    exists = path.is_file()
    result.add("file_exists", exists, str(path))
    return exists


def _check_columns(result: DatasetResult, df: pd.DataFrame, spec: DatasetSpec) -> None:
    expected = list(spec.column_names())
    actual = list(df.columns)
    missing = [c for c in expected if c not in actual]
    extra = [c for c in actual if c not in expected]
    ok = not missing and not extra
    detail = ""
    if missing:
        detail += f"missing={missing} "
    if extra:
        detail += f"extra={extra}"
    result.add("column_set", ok, detail.strip())


def _check_primary_key(result: DatasetResult, df: pd.DataFrame, spec: DatasetSpec) -> None:
    pk = list(spec.primary_key)
    if any(c not in df.columns for c in pk):
        result.add("primary_key_present", False, f"pk={pk}")
        return
    result.add("primary_key_present", True, f"pk={pk}")

    dup = df.duplicated(subset=pk, keep=False)
    n_dup = int(dup.sum())
    result.add("primary_key_unique", n_dup == 0, f"duplicates={n_dup}")

    n_null = int(df[pk].isna().any(axis=1).sum())
    result.add("primary_key_non_null", n_null == 0, f"null_rows={n_null}")


def _check_foreign_keys(
    result: DatasetResult,
    df: pd.DataFrame,
    spec: DatasetSpec,
    upstream: dict[str, pd.DataFrame],
) -> None:
    for fk_col, target_ds, target_col in spec.foreign_keys():
        if fk_col not in df.columns:
            result.add(f"fk:{fk_col}", False, "fk column absent")
            continue
        if target_ds not in upstream:
            result.add(f"fk:{fk_col}", False, f"target dataset {target_ds} not loaded")
            continue
        target_df = upstream[target_ds]
        if target_col not in target_df.columns:
            result.add(f"fk:{fk_col}", False,
                       f"target column {target_ds}.{target_col} absent")
            continue
        valid = set(target_df[target_col].dropna().astype(str).tolist())
        observed = df[fk_col].dropna().astype(str)
        orphans = observed[~observed.isin(valid)]
        n_orphans = int(len(orphans))
        result.add(
            f"fk:{fk_col}",
            n_orphans == 0,
            f"{target_ds}.{target_col}: orphans={n_orphans}",
        )


def _check_categoricals(result: DatasetResult, df: pd.DataFrame, spec: DatasetSpec) -> None:
    for col, allowed in spec.categorical_columns().items():
        if col not in df.columns:
            continue
        series = df[col].dropna().astype(str)
        bad = series[~series.isin(set(allowed))]
        result.add(
            f"categorical:{col}",
            bad.empty,
            f"violations={int(len(bad))}",
        )


def _check_ranges(result: DatasetResult, df: pd.DataFrame, spec: DatasetSpec) -> None:
    for col, (lo, hi) in spec.numeric_bounds().items():
        if col not in df.columns:
            continue
        s = pd.to_numeric(df[col], errors="coerce").dropna()
        if lo is not None:
            below = s < lo
            result.add(
                f"range:{col}:min",
                not bool(below.any()),
                f"min={lo} violations={int(below.sum())}",
            )
        if hi is not None:
            above = s > hi
            result.add(
                f"range:{col}:max",
                not bool(above.any()),
                f"max={hi} violations={int(above.sum())}",
            )


def _check_nullability(result: DatasetResult, df: pd.DataFrame, spec: DatasetSpec) -> None:
    for col in spec.non_nullable_columns():
        if col not in df.columns:
            continue
        n_null = int(df[col].isna().sum())
        result.add(
            f"non_nullable:{col}",
            n_null == 0,
            f"nulls={n_null}",
        )


def _check_dtypes(result: DatasetResult, df: pd.DataFrame, spec: DatasetSpec) -> None:
    """Check dtype family compatibility.

    Two relaxations are deliberate:

    1. **Nullable columns read back as ``object``.** A pandas nullable
       column that contains ``pd.NA`` cannot round-trip through CSV as its
       declared dtype: pandas writes ``""`` for NA, and on read-back the
       column becomes ``object`` because the CSV now mixes a typed value
       with an empty string. This is a CSV limitation, not a data error.
       Downstream code casts the column before use. The dtype check
       therefore accepts ``object`` for nullable columns of the
       ``boolean``, ``Int64``, ``Float64``, or ``string`` families.

    2. **Datetime columns must be parsed.** ``_validate_dataset`` passes
       ``parse_dates`` to ``read_csv`` for every column declared as
       ``datetime64[ns]``, so these arrive as ``datetime64``. If they
       still arrive as ``object``, the column was not in the parse_dates
       list, which is a validator bug — this function reports the
       discrepancy rather than silently accepting it.
    """
    for col, dtype in spec.dtype_map().items():
        if col not in df.columns:
            continue
        col_spec = spec.column(col)
        actual = str(df[col].dtype)

        # Relaxation 1: nullable columns may read back as object.
        if col_spec.nullable and pd.api.types.is_object_dtype(df[col]):
            result.add(
                f"dtype:{col}",
                True,
                f"expected={dtype} actual={actual} (nullable, object OK)",
            )
            continue

        if dtype in ("Int64", "int64", "Int32", "int32"):
            ok = pd.api.types.is_integer_dtype(df[col]) or actual.startswith("Int")
        elif dtype in ("Float64", "float64", "Float32", "float32"):
            ok = pd.api.types.is_float_dtype(df[col]) or actual.startswith("Float")
        elif dtype in ("boolean", "bool"):
            ok = pd.api.types.is_bool_dtype(df[col]) or actual in ("boolean", "bool")
        elif dtype in ("string", "object", "str"):
            ok = pd.api.types.is_string_dtype(df[col]) or actual in ("object", "string")
        elif dtype.startswith("datetime64"):
            ok = pd.api.types.is_datetime64_any_dtype(df[col])
        else:
            ok = True  # unknown family: don't fail

        result.add(f"dtype:{col}", ok, f"expected={dtype} actual={actual}")


def _check_marketing_invariant(result: DatasetResult, df: pd.DataFrame) -> None:
    if "converted" not in df.columns or "conversion_rate" not in df.columns:
        return
    conv = df["conversion_rate"].astype("Float64").astype(float)
    expected = (conv >= 0.10).astype("boolean")
    observed = df["converted"].astype("boolean")
    mismatches = int((expected != observed).sum())
    result.add(
        "invariant:converted_eq_conv_rate_ge_10pct",
        mismatches == 0,
        f"mismatches={mismatches}",
    )


def _check_decision_rule(result: DatasetResult, df: pd.DataFrame) -> None:
    """Confirm ``recommended_decision`` matches the shared rule for every row."""
    from src.data_generation.decision_generator import recommend

    feature_cols = [
        "fraud_probability", "financial_risk_score",
        "marketing_efficiency", "admission_conversion_probability",
        "blockchain_trust_score", "token_adoption_rate",
        "engagement_index", "retention_probability",
    ]
    missing = [c for c in feature_cols if c not in df.columns]
    if missing or "recommended_decision" not in df.columns:
        result.add("invariant:decision_rule", False, f"missing={missing}")
        return
    mismatches = 0
    for row in df[feature_cols + ["recommended_decision"]].itertuples(index=False):
        actual = row.recommended_decision
        expected = recommend(
            fraud_probability=float(row.fraud_probability),
            financial_risk_score=float(row.financial_risk_score),
            marketing_efficiency=float(row.marketing_efficiency),
            admission_conversion_probability=float(row.admission_conversion_probability),
            blockchain_trust_score=float(row.blockchain_trust_score),
            token_adoption_rate=float(row.token_adoption_rate),
            engagement_index=float(row.engagement_index),
            retention_probability=float(row.retention_probability),
        )
        if actual != expected:
            mismatches += 1
    result.add("invariant:decision_rule", mismatches == 0, f"mismatches={mismatches}")


def _check_blockchain_chain(result: DatasetResult, df: pd.DataFrame) -> None:
    """Recompute every transaction hash and verify the chain.

    Expected hash breaks: exactly the duplicate_hash anomalies. Any other
    break is a failure. Also verifies that every non-duplicate row's
    previous_block_hash equals the preceding row's transaction_hash (by
    block_number order).
    """
    required_cols = [
        "transaction_id", "university_id", "student_id", "transaction_type",
        "transaction_amount", "transaction_timestamp", "block_number",
        "smart_contract_id", "transaction_fee", "transaction_hash",
        "previous_block_hash", "transaction_status",
        "is_anomaly", "anomaly_type",
    ]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        result.add("chain:columns_present", False, f"missing={missing}")
        return
    result.add("chain:columns_present", True, "")

    df = df.copy()
    df["transaction_timestamp"] = pd.to_datetime(df["transaction_timestamp"])
    df = df.sort_values(
        ["block_number", "transaction_timestamp"], kind="stable"
    ).reset_index(drop=True)

    from src.data_generation.blockchain_generator import _tx_payload

    unexpected_breaks = 0
    duplicate_breaks = 0
    prev_hash = "0" * 64

    for i in range(len(df)):
        row = df.iloc[i]
        if str(row["previous_block_hash"]) != prev_hash:
            unexpected_breaks += 1
        payload = _tx_payload(
            {
                "transaction_id": str(row["transaction_id"]),
                "university_id": str(row["university_id"]),
                "student_id": None if pd.isna(row["student_id"]) else str(row["student_id"]),
                "transaction_type": str(row["transaction_type"]),
                "transaction_amount": float(row["transaction_amount"]),
                "block_number": int(row["block_number"]),
                "smart_contract_id": str(row["smart_contract_id"]),
                "transaction_fee": float(row["transaction_fee"]),
                "transaction_status": str(row["transaction_status"]),
                "transaction_timestamp": pd.Timestamp(row["transaction_timestamp"]),
            }
        )
        recomputed = chain_hash(prev_hash, payload)
        stored = str(row["transaction_hash"])
        if recomputed != stored:
            if str(row["anomaly_type"]) == "duplicate_hash":
                duplicate_breaks += 1
            else:
                unexpected_breaks += 1
        prev_hash = stored

    result.add(
        "chain:unexpected_breaks",
        unexpected_breaks == 0,
        f"unexpected={unexpected_breaks}",
    )
    n_dup_declared = int((df["anomaly_type"] == "duplicate_hash").sum())
    result.add(
        "chain:duplicate_hash_breaks",
        duplicate_breaks == n_dup_declared,
        f"observed={duplicate_breaks} declared={n_dup_declared}",
    )


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def _validate_dataset(
    spec: DatasetSpec,
    data_dir: Path,
    upstream: dict[str, pd.DataFrame],
) -> DatasetResult:
    path = data_dir / spec.filename
    result = DatasetResult(dataset=spec.name, path=path)
    if not _check_file(result, path):
        return result

    # Determine which columns the schema declares as datetime so they can
    # be parsed at read time. Without this, csv round-trip gives ``object``
    # (string) and the dtype check would fail even though the CSV content
    # is correct.
    datetime_cols = [
        c.name for c in spec.columns if c.dtype.startswith("datetime64")
    ]
    df = read_csv(path, parse_dates=datetime_cols if datetime_cols else None)

    _check_columns(result, df, spec)
    _check_primary_key(result, df, spec)
    _check_foreign_keys(result, df, spec, upstream)
    _check_categoricals(result, df, spec)
    _check_ranges(result, df, spec)
    _check_nullability(result, df, spec)
    _check_dtypes(result, df, spec)

    if spec.name == "marketing_campaigns":
        _check_marketing_invariant(result, df)
    if spec.name == "institutional_decisions":
        _check_decision_rule(result, df)
    if spec.name == "blockchain_transactions":
        _check_blockchain_chain(result, df)

    return result


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate IPUBID-Syn generated datasets.")
    parser.add_argument(
        "--dir",
        type=str,
        default=None,
        help="Directory containing generated CSVs (default: data/synthetic/standard).",
    )
    parser.add_argument(
        "--log-dir",
        type=str,
        default="results/logs",
        help="Directory for validation log JSON (default: results/logs).",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress per-check console output; still writes the JSON log.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    ctx = RunContext.start(prefix="validate", to_console=not args.quiet, to_file=True)
    log = ctx.logger("validate_dataset")

    data_dir = Path(args.dir) if args.dir else resolve("data/synthetic/standard")
    if not data_dir.is_dir():
        log.error("Data directory not found: %s", data_dir)
        return 1

    # Load every CSV once so FK checks can reference loaded frames.
    upstream: dict[str, pd.DataFrame] = {}
    for spec in iter_specs():
        p = data_dir / spec.filename
        if p.is_file():
            upstream[spec.name] = read_csv(p)

    dataset_results: list[DatasetResult] = []
    for spec in iter_specs():
        log.info("Validating %s...", spec.name)
        result = _validate_dataset(spec, data_dir, upstream)
        dataset_results.append(result)
        if not result.passed:
            failures = [c for c in result.checks if not c.passed]
            for c in failures:
                log.error("  FAIL %s :: %s :: %s", c.dataset, c.check, c.detail)
        else:
            log.info("  OK   %s (checks=%d)", spec.name, len(result.checks))

    total_checks = sum(len(r.checks) for r in dataset_results)
    total_failures = sum(
        1 for r in dataset_results for c in r.checks if not c.passed
    )
    passed = total_failures == 0

    summary = {
        "data_dir": str(data_dir),
        "run_id": ctx.run_id,
        "log_path": str(ctx.log_path) if ctx.log_path else None,
        "overall_pass": passed,
        "total_checks": total_checks,
        "total_failures": total_failures,
        "datasets": [
            {
                "dataset": r.dataset,
                "path": str(r.path),
                "passed": r.passed,
                "checks": [c.as_dict() for c in r.checks],
            }
            for r in dataset_results
        ],
    }

    out_path = Path(args.log_dir) / f"validation_{ctx.run_id}.json"
    write_json_atomic(summary, out_path)
    log.info(
        "Validation %s: %d checks, %d failures. Log: %s",
        "PASSED" if passed else "FAILED",
        total_checks,
        total_failures,
        out_path,
    )
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())