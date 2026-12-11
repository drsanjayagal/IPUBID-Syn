"""Dataset F — synthetic DeFi transactions.

Risk model
----------
Each transaction's features are drawn independently. A latent score is then
computed as the documented linear combination below, plus Gaussian noise:

    risk = (1.0 * (1 - liquidity_score)
          + 1.2 * volatility_index
          + 0.8 * (1 - collateral_norm)
          + 0.5 * (1 - lending_activity)
          + 1.0 * smart_contract_risk)

where ``collateral_norm = (collateral_ratio - 1.05) / (3.00 - 1.05)``.

``financial_risk_label`` is set to ``True`` for the top fraction of scores
matching ``class_imbalance.defi_high_risk_rate`` (default 0.08). This makes
the positive rate exact and controlled, rather than noisy.

Anomalies
---------
Four subtypes are injected per ``anomalies.defi`` config:

- ``collateral_breach``   collateral_ratio pushed to its floor (1.05-1.15)
- ``liquidation_cascade`` high volatility + low liquidity + high lending
- ``wash_pattern``        high amount + low liquidity + high smart-contract risk
- ``oracle_deviation``    volatility_index pushed to its ceiling (0.95-1.00)

All anomaly rows also receive ``transaction_anomaly=True`` and are shifted into
the top quantile of the latent score, so that ``financial_risk_label`` is
positive for them at a much higher rate than for non-anomalies. This is what
gives E5 (DeFi risk prediction) a learnable signal.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..utils.hashing import sha256_file
from ..utils.io_utils import read_csv, write_csv_atomic, write_json_atomic
from .schema import DEFI_TRANSACTIONS

_REPAYMENT_STATES: tuple[str, ...] = ("repaid", "outstanding", "defaulted")
_REPAYMENT_PROBS: tuple[float, ...] = (0.70, 0.22, 0.08)

_COLLATERAL_MIN = 1.05
_COLLATERAL_MAX = 3.00


def _collateral_norm(x: np.ndarray) -> np.ndarray:
    return np.clip((x - _COLLATERAL_MIN) / (_COLLATERAL_MAX - _COLLATERAL_MIN), 0.0, 1.0)


def _latent_risk(
    liquidity: np.ndarray,
    volatility: np.ndarray,
    collateral: np.ndarray,
    lending: np.ndarray,
    contract: np.ndarray,
) -> np.ndarray:
    return (
        1.0 * (1.0 - liquidity)
        + 1.2 * volatility
        + 0.8 * (1.0 - _collateral_norm(collateral))
        + 0.5 * (1.0 - lending)
        + 1.0 * contract
    )


def generate(
    *,
    profile: str,
    n_defi_transactions: int,
    config: dict,
    rng: np.random.Generator,
    out_dir: Path,
    upstream: dict[str, Path] | None = None,
) -> dict:
    """Generate ``defi_transactions.csv`` and return a result descriptor."""
    if upstream is None or "universities" not in upstream or "students" not in upstream:
        raise ValueError("defi_generator requires upstream['universities'] and upstream['students'].")

    n = int(n_defi_transactions)
    if n <= 0:
        raise ValueError(f"n_defi_transactions must be positive, got {n}")

    universities_df = read_csv(upstream["universities"])
    students_df = read_csv(upstream["students"])
    if universities_df.empty or students_df.empty:
        raise ValueError("Upstream universities or students dataset is empty.")

    # ----- config --------------------------------------------------------
    defi_cfg = config.get("defi", {})
    coll_range = tuple(float(x) for x in defi_cfg.get("collateral_ratio_range", [1.05, 3.00]))
    liq_range = tuple(float(x) for x in defi_cfg.get("liquidity_score_range", [0.0, 1.0]))
    vol_range = tuple(float(x) for x in defi_cfg.get("volatility_index_range", [0.0, 1.0]))
    lend_range = tuple(float(x) for x in defi_cfg.get("lending_activity_range", [0.0, 1.0]))
    scr_range = tuple(float(x) for x in defi_cfg.get("smart_contract_risk_range", [0.0, 1.0]))

    class_cfg = config.get("class_imbalance", {})
    positive_rate = float(class_cfg.get("defi_high_risk_rate", 0.08))

    anom_cfg = config.get("anomalies", {}).get("defi", {})
    anom_rate = float(anom_cfg.get("rate", 0.05))
    anom_weights = anom_cfg.get(
        "types",
        {"collateral_breach": 0.35, "liquidation_cascade": 0.25,
         "wash_pattern": 0.20, "oracle_deviation": 0.20},
    )

    temporal = config.get("temporal", {})
    start_date = pd.Timestamp(temporal.get("start_date", "2023-01-01"))
    end_date = pd.Timestamp(temporal.get("end_date", "2024-12-31"))
    span_seconds = int((end_date - start_date).total_seconds())

    # ----- IDs -----------------------------------------------------------
    student_ids = students_df["student_id"].astype(str).to_numpy()
    student_unis = students_df["university_id"].astype(str).to_numpy()

    pick = rng.integers(0, len(student_ids), size=n)
    uni_ids = student_unis[pick]
    stud_ids = student_ids[pick]

    # ----- base features -------------------------------------------------
    liquidity = rng.uniform(*liq_range, size=n)
    volatility = rng.uniform(*vol_range, size=n)
    collateral = rng.uniform(*coll_range, size=n)
    lending = rng.uniform(*lend_range, size=n)
    contract = rng.uniform(*scr_range, size=n)

    # Base amount: lognormal, so long tail.
    # np.random.Generator.normal uses ``loc``/``scale``, not ``mean``/``sigma``.
    amount = np.exp(rng.normal(loc=10.0, scale=1.0, size=n))
    amount = np.clip(amount, 1.0, 5_000_000.0)

    # ----- anomalies -----------------------------------------------------
    n_anom = int(round(n * anom_rate))
    n_breach = int(round(n_anom * float(anom_weights.get("collateral_breach", 0.35))))
    n_cascade = int(round(n_anom * float(anom_weights.get("liquidation_cascade", 0.25))))
    n_wash = int(round(n_anom * float(anom_weights.get("wash_pattern", 0.20))))
    n_oracle = n_anom - n_breach - n_cascade - n_wash
    if n_oracle < 0:
        n_oracle = 0

    idx = rng.permutation(n)
    cursor = 0

    is_anom = np.zeros(n, dtype=bool)

    # collateral_breach: push collateral to near-floor
    sel = idx[cursor:cursor + n_breach]
    cursor += n_breach
    collateral[sel] = rng.uniform(_COLLATERAL_MIN, _COLLATERAL_MIN + 0.10, size=sel.size)
    is_anom[sel] = True

    # liquidation_cascade: high volatility, low liquidity, high lending
    sel = idx[cursor:cursor + n_cascade]
    cursor += n_cascade
    volatility[sel] = rng.uniform(0.85, 1.0, size=sel.size)
    liquidity[sel] = rng.uniform(0.0, 0.10, size=sel.size)
    lending[sel] = rng.uniform(0.90, 1.0, size=sel.size)
    is_anom[sel] = True

    # wash_pattern: high amount, low liquidity, high contract risk
    sel = idx[cursor:cursor + n_wash]
    cursor += n_wash
    # Same fix: Generator.normal takes loc/scale.
    amount[sel] = np.exp(rng.normal(loc=13.0, scale=0.5, size=sel.size))
    amount[sel] = np.clip(amount[sel], 1.0, 5_000_000.0)
    liquidity[sel] = rng.uniform(0.0, 0.10, size=sel.size)
    contract[sel] = rng.uniform(0.80, 1.0, size=sel.size)
    is_anom[sel] = True

    # oracle_deviation: push volatility to ceiling
    sel = idx[cursor:cursor + n_oracle]
    cursor += n_oracle
    volatility[sel] = rng.uniform(0.95, 1.0, size=sel.size)
    is_anom[sel] = True

    # ----- risk score and label -----------------------------------------
    score = _latent_risk(liquidity, volatility, collateral, lending, contract)
    score = score + rng.normal(0.0, 0.10, size=n)

    # Shift anomaly scores upward so they mostly exceed the threshold.
    score[is_anom] = score[is_anom] + 1.0

    threshold = float(np.quantile(score, 1.0 - positive_rate))
    financial_risk = score > threshold

    # ----- timestamps ----------------------------------------------------
    random_seconds = rng.integers(0, span_seconds, size=n)
    timestamps = start_date + pd.to_timedelta(random_seconds, unit="s")

    # ----- repayment status ----------------------------------------------
    # Higher risk -> more likely defaulted / outstanding.
    repayment = np.empty(n, dtype=object)
    for i in range(n):
        if financial_risk[i]:
            probs = (0.35, 0.45, 0.20)
        else:
            probs = _REPAYMENT_PROBS
        repayment[i] = _REPAYMENT_STATES[int(rng.choice(3, p=probs))]

    # ----- assemble ------------------------------------------------------
    df = pd.DataFrame(
        {
            "university_id": uni_ids,
            "student_id": stud_ids,
            "transaction_amount": np.round(amount, 4),
            "liquidity_score": np.round(liquidity, 6),
            "volatility_index": np.round(volatility, 6),
            "collateral_ratio": np.round(collateral, 6),
            "lending_activity": np.round(lending, 6),
            "repayment_status": repayment,
            "smart_contract_risk": np.round(contract, 6),
            "transaction_timestamp": timestamps,
            "transaction_anomaly": is_anom,
            "financial_risk_label": financial_risk,
        }
    )

    df = df.sort_values("transaction_timestamp", kind="stable").reset_index(drop=True)
    df["transaction_id"] = [f"DF-{i + 1:07d}" for i in range(len(df))]

    df = df[list(DEFI_TRANSACTIONS.column_names())]
    for col, dtype in DEFI_TRANSACTIONS.dtype_map().items():
        df[col] = df[col].astype(dtype)

    out_path = Path(out_dir) / DEFI_TRANSACTIONS.filename
    write_csv_atomic(df, out_path, float_format="%.6f")

    positive = float(df["financial_risk_label"].astype("Float64").astype(float).mean())
    anomal = float(df["transaction_anomaly"].astype("Float64").astype(float).mean())
    label_in_anom = float(
        df.loc[df["transaction_anomaly"].astype("Float64").astype(float) > 0.5,
               "financial_risk_label"].astype("Float64").astype(float).mean()
    ) if is_anom.any() else 0.0
    label_in_normal = float(
        df.loc[df["transaction_anomaly"].astype("Float64").astype(float) == 0,
               "financial_risk_label"].astype("Float64").astype(float).mean()
    )

    meta = {
        "dataset": "defi_transactions",
        "profile": profile,
        "row_count": int(len(df)),
        "columns": list(df.columns),
        "checksum_sha256": sha256_file(out_path),
        "filename": DEFI_TRANSACTIONS.filename,
        "risk_model": {
            "threshold": threshold,
            "target_positive_rate": positive_rate,
        },
        "observed_stats": {
            "financial_risk_positive_rate": positive,
            "anomaly_rate": anomal,
            "label_positive_rate_within_anomalies": label_in_anom,
            "label_positive_rate_within_normal": label_in_normal,
            "anomaly_counts_configured": {
                "collateral_breach": int(n_breach),
                "liquidation_cascade": int(n_cascade),
                "wash_pattern": int(n_wash),
                "oracle_deviation": int(n_oracle),
            },
        },
        "config_fingerprint": {
            "anom_rate": anom_rate,
            "anom_weights": anom_weights,
            "collateral_range": list(coll_range),
        },
    }
    meta_path = Path(out_dir) / "defi_transactions.meta.json"
    write_json_atomic(meta, meta_path)

    return {
        "dataset": "defi_transactions",
        "path": str(out_path),
        "row_count": int(len(df)),
        "checksum": meta["checksum_sha256"],
        "metadata_path": str(meta_path),
    }