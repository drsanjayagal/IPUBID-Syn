"""Dataset G — institutional decision support at (university, period) grain.

The eight feature columns are aggregated per (university, month) from upstream
datasets. The primary target ``institutional_performance_score`` is a noisy
linear combination of them, plus an **unobserved latent quality residual** that
is drawn once per university (never written to disk). This makes the target
learnable from features while keeping the ceiling below perfect prediction.

The ``recommended_decision`` label is assigned by the rule in
:func:`recommend`, which is imported and reused by
``src/decision_support/decision_engine.py`` (FILE 080). Tests assert that both
implementations produce identical labels on the same inputs.

Aggregation fallbacks
---------------------
Some (university, month) combinations have no upstream activity (small datasets
in the lightweight profile). In that case, the feature falls back to a per-
university time-average drawn from the previous period, or, if no previous
period, to the cross-university median for that period. Fallbacks are recorded
in metadata so that the validator can flag any that exceeded the configured
threshold.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..utils.hashing import sha256_file
from ..utils.io_utils import read_csv, write_csv_atomic, write_json_atomic
from .schema import INSTITUTIONAL_DECISIONS, RECOMMENDED_DECISIONS

_N_PERIODS = 24
_PERIOD_START = pd.Timestamp("2023-01-01")

# Rule coefficients (the target is a noisy linear combination of these).
_TARGET_COEFFICIENTS: dict[str, float] = {
    "marketing_efficiency": 0.80,
    "engagement_index": 0.70,
    "blockchain_trust_score": 0.60,
    "token_adoption_rate": 0.50,
    "financial_risk_score": -0.80,
    "fraud_probability": -0.60,
    "admission_conversion_probability": 0.40,
    "retention_probability": 0.50,
}
_TARGET_INTERCEPT = -0.30
_UNIVERSITY_LATENT_SD = 0.10
_PERIOD_NOISE_SD = 0.05


# ---------------------------------------------------------------------------
# Shared recommendation rule (imported by decision_engine.py in FILE 080).
# ---------------------------------------------------------------------------

def recommend(
    *,
    fraud_probability: float,
    financial_risk_score: float,
    marketing_efficiency: float,
    admission_conversion_probability: float,
    blockchain_trust_score: float,
    token_adoption_rate: float,
    engagement_index: float,
    retention_probability: float,
) -> str:
    """Return one of :data:`RECOMMENDED_DECISIONS` for a given feature row.

    The rule is deterministic and total (covers every input combination).
    Order of evaluation matters and is part of the contract.
    """
    if fraud_probability > 0.60 or financial_risk_score > 0.70:
        return "tighten_financial_risk_controls"
    if marketing_efficiency < 0.40 and admission_conversion_probability < 0.30:
        return "increase_marketing_investment"
    if blockchain_trust_score < 0.50 or fraud_probability > 0.40:
        return "optimize_blockchain_readiness"
    if token_adoption_rate < 0.30:
        return "expand_token_loyalty_program"
    if engagement_index < 0.40 or retention_probability < 0.60:
        return "review_retention_initiatives"
    return "maintain_current_strategy"


def _period_window(period: int) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Return ``[start, end)`` for monthly period ``period`` (1-indexed)."""
    start = _PERIOD_START + pd.DateOffset(months=period - 1)
    end = _PERIOD_START + pd.DateOffset(months=period)
    return pd.Timestamp(start), pd.Timestamp(end)


# ---------------------------------------------------------------------------
# Aggregators (per university, per period).
# ---------------------------------------------------------------------------

def _agg_marketing(marketing: pd.DataFrame, uni: str, start: pd.Timestamp, end: pd.Timestamp) -> dict[str, float]:
    sub = marketing[
        (marketing["university_id"] == uni)
        & (marketing["campaign_date"] >= start)
        & (marketing["campaign_date"] < end)
    ]
    if sub.empty:
        return {"marketing_efficiency": np.nan, "admission_conversion_probability": np.nan}
    conv = sub["conversion_rate"].astype("Float64").astype(float).fillna(0.0)
    converted = sub["converted"].astype("Float64").astype(float).fillna(0.0)
    eff = float(np.clip(conv.mean() / 0.05, 0.0, 1.0))
    return {
        "marketing_efficiency": eff,
        "admission_conversion_probability": float(converted.mean()),
    }


def _agg_students(students_uni: pd.DataFrame, rng: np.random.Generator) -> dict[str, float]:
    if students_uni.empty:
        return {"engagement_index": np.nan, "retention_probability": np.nan}
    sample_n = min(200, len(students_uni))
    sample = students_uni.sample(n=sample_n, random_state=int(rng.integers(0, 2**31 - 1)))
    eng = sample["engagement_score"].astype("Float64").astype(float).fillna(0.5)
    ret = sample["retention_status"].astype("Float64").astype(float).fillna(0.5)
    return {
        "engagement_index": float(eng.mean()),
        "retention_probability": float(ret.mean()),
    }


def _agg_blockchain(blockchain: pd.DataFrame, uni: str, start: pd.Timestamp, end: pd.Timestamp) -> dict[str, float]:
    sub = blockchain[
        (blockchain["university_id"] == uni)
        & (blockchain["transaction_timestamp"] >= start)
        & (blockchain["transaction_timestamp"] < end)
    ]
    if sub.empty:
        return {"blockchain_trust_score": np.nan, "fraud_probability": np.nan}
    anomaly_rate = float(sub["is_anomaly"].astype("Float64").astype(float).mean())
    success_rate = float(
        (sub["transaction_status"] == "success").astype("Float64").astype(float).mean()
    )
    trust = float(np.clip(success_rate * (1.0 - anomaly_rate), 0.0, 1.0))
    fraud = float(np.clip(anomaly_rate * 2.0, 0.0, 1.0))
    return {"blockchain_trust_score": trust, "fraud_probability": fraud}


def _agg_tokens(tokens: pd.DataFrame, uni: str, start: pd.Timestamp, end: pd.Timestamp, n_students_uni: int) -> dict[str, float]:
    sub = tokens[
        (tokens["university_id"] == uni)
        & (tokens["transaction_timestamp"] >= start)
        & (tokens["transaction_timestamp"] < end)
    ]
    if sub.empty or n_students_uni == 0:
        return {"token_adoption_rate": np.nan}
    unique_students = sub["student_id"].nunique()
    rate = float(min(1.0, unique_students / max(1, n_students_uni)))
    return {"token_adoption_rate": rate}


def _agg_defi(defi: pd.DataFrame, uni: str, start: pd.Timestamp, end: pd.Timestamp) -> dict[str, float]:
    sub = defi[
        (defi["university_id"] == uni)
        & (defi["transaction_timestamp"] >= start)
        & (defi["transaction_timestamp"] < end)
    ]
    if sub.empty:
        return {"financial_risk_score": np.nan}
    return {"financial_risk_score": float(sub["financial_risk_label"].astype("Float64").astype(float).mean())}


# ---------------------------------------------------------------------------
# Main generator.
# ---------------------------------------------------------------------------

def generate(
    *,
    profile: str,
    n_periods: int,
    config: dict,
    rng: np.random.Generator,
    out_dir: Path,
    upstream: dict[str, Path] | None = None,
) -> dict:
    """Generate ``institutional_decisions.csv`` and return a result descriptor."""
    required = {"universities", "students", "marketing_campaigns",
                "blockchain_transactions", "token_transactions", "defi_transactions"}
    if upstream is None or not required.issubset(upstream):
        raise ValueError(f"decision_generator requires upstream {sorted(required)}.")

    n_periods = int(n_periods)
    if n_periods <= 0:
        raise ValueError(f"n_periods must be positive, got {n_periods}")

    universities = read_csv(upstream["universities"])
    students = read_csv(upstream["students"])
    marketing = read_csv(upstream["marketing_campaigns"], parse_dates=["campaign_date"])
    blockchain = read_csv(upstream["blockchain_transactions"], parse_dates=["transaction_timestamp"])
    tokens = read_csv(upstream["token_transactions"], parse_dates=["transaction_timestamp"])
    defi = read_csv(upstream["defi_transactions"], parse_dates=["transaction_timestamp"])

    if universities.empty or students.empty:
        raise ValueError("universities or students dataset is empty.")

    # Per-university latent (never written). Same university's rows share it.
    uni_ids = universities["university_id"].astype(str).tolist()
    uni_latent = dict(zip(uni_ids, rng.normal(0.0, _UNIVERSITY_LATENT_SD, size=len(uni_ids))))

    # Precompute student groups once.
    student_groups = {
        uid: students[students["university_id"] == uid].copy()
        for uid in uni_ids
    }
    n_students_per_uni = {uid: len(g) for uid, g in student_groups.items()}

    # Precompute per-university means used by fallbacks.
    def _global_mean(series: pd.Series) -> float:
        return float(series.astype("Float64").astype(float).mean()) if len(series) else 0.5

    marketing_conv_mean = _global_mean(marketing["conversion_rate"]) if "conversion_rate" in marketing else 0.05
    marketing_converted_mean = _global_mean(marketing["converted"]) if "converted" in marketing else 0.12
    blockchain_anomaly_mean = _global_mean(blockchain["is_anomaly"]) if "is_anomaly" in blockchain else 0.02
    blockchain_success_mean = _global_mean((blockchain["transaction_status"] == "success").astype(float)) if "transaction_status" in blockchain else 0.97
    defi_positive_mean = _global_mean(defi["financial_risk_label"]) if "financial_risk_label" in defi else 0.08

    records: list[dict[str, Any]] = []
    fallback_counts: dict[str, int] = {k: 0 for k in _TARGET_COEFFICIENTS}

    for uid in uni_ids:
        last_features: dict[str, float] | None = None
        student_uni = student_groups[uid]
        for period in range(1, n_periods + 1):
            start, end = _period_window(period)

            m = _agg_marketing(marketing, uid, start, end)
            s = _agg_students(student_uni, rng)
            b = _agg_blockchain(blockchain, uid, start, end)
            t = _agg_tokens(tokens, uid, start, end, n_students_per_uni[uid])
            d = _agg_defi(defi, uid, start, end)

            features: dict[str, float] = {
                "marketing_efficiency": m["marketing_efficiency"],
                "engagement_index": s["engagement_index"],
                "blockchain_trust_score": b["blockchain_trust_score"],
                "token_adoption_rate": t["token_adoption_rate"],
                "financial_risk_score": d["financial_risk_score"],
                "fraud_probability": b["fraud_probability"],
                "admission_conversion_probability": m["admission_conversion_probability"],
                "retention_probability": s["retention_probability"],
            }

            # Fallbacks: previous period -> global mean.
            global_defaults = {
                "marketing_efficiency": float(np.clip(marketing_conv_mean / 0.05, 0.0, 1.0)),
                "engagement_index": 0.55,
                "blockchain_trust_score": float(np.clip(blockchain_success_mean * (1 - blockchain_anomaly_mean), 0.0, 1.0)),
                "token_adoption_rate": 0.30,
                "financial_risk_score": defi_positive_mean,
                "fraud_probability": float(np.clip(blockchain_anomaly_mean * 2.0, 0.0, 1.0)),
                "admission_conversion_probability": marketing_converted_mean,
                "retention_probability": 0.75,
            }

            for k in list(features):
                if features[k] is None or np.isnan(features[k]):
                    fallback_counts[k] += 1
                    if last_features is not None:
                        features[k] = float(last_features[k])
                    else:
                        features[k] = float(global_defaults[k])

            features = {k: float(np.clip(v, 0.0, 1.0)) for k, v in features.items()}
            last_features = dict(features)

            # Target: noisy linear combination + latent + period noise.
            raw = _TARGET_INTERCEPT + sum(
                coeff * features[name] for name, coeff in _TARGET_COEFFICIENTS.items()
            )
            raw += uni_latent[uid] + rng.normal(0.0, _PERIOD_NOISE_SD)
            score = float(1.0 / (1.0 + np.exp(-raw)))

            decision = recommend(**features)

            records.append(
                {
                    "university_id": uid,
                    "period": period,
                    **features,
                    "institutional_performance_score": score,
                    "recommended_decision": decision,
                }
            )

    df = pd.DataFrame.from_records(records)
    df = df[list(INSTITUTIONAL_DECISIONS.column_names())]
    for col, dtype in INSTITUTIONAL_DECISIONS.dtype_map().items():
        df[col] = df[col].astype(dtype)

    out_path = Path(out_dir) / INSTITUTIONAL_DECISIONS.filename
    write_csv_atomic(df, out_path, float_format="%.6f")

    decision_counts = df["recommended_decision"].astype(str).value_counts().to_dict()
    perf = df["institutional_performance_score"].astype(float)

    meta = {
        "dataset": "institutional_decisions",
        "profile": profile,
        "row_count": int(len(df)),
        "columns": list(df.columns),
        "checksum_sha256": sha256_file(out_path),
        "filename": INSTITUTIONAL_DECISIONS.filename,
        "target_model": {
            "coefficients": dict(_TARGET_COEFFICIENTS),
            "intercept": _TARGET_INTERCEPT,
            "university_latent_sd": _UNIVERSITY_LATENT_SD,
            "period_noise_sd": _PERIOD_NOISE_SD,
        },
        "observed_stats": {
            "decision_counts": {str(k): int(v) for k, v in decision_counts.items()},
            "performance_mean": float(perf.mean()),
            "performance_std": float(perf.std()),
            "performance_min": float(perf.min()),
            "performance_max": float(perf.max()),
            "fallback_counts": {k: int(v) for k, v in fallback_counts.items()},
            "total_rows": int(len(df)),
        },
        "allowed_decisions": list(RECOMMENDED_DECISIONS),
    }
    meta_path = Path(out_dir) / "institutional_decisions.meta.json"
    write_json_atomic(meta, meta_path)

    return {
        "dataset": "institutional_decisions",
        "path": str(out_path),
        "row_count": int(len(df)),
        "checksum": meta["checksum_sha256"],
        "metadata_path": str(meta_path),
    }