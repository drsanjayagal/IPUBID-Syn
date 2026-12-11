"""Dataset E — synthetic tokenomics transactions.

Causal structure
----------------
Per-student transaction count is Poisson with mean proportional to that
student's ``engagement_score`` from ``students.csv``. This preserves the
causal chain declared in the schema:

    engagement -> token participation -> reward effectiveness -> loyalty -> retention

Circulation semantics
---------------------
``token_circulation_delta`` is signed per transaction type:

- ``issuance``              +amount
- ``reward_allocation``     +amount
- ``referral_reward``       +amount
- ``loyalty_participation`` +amount  (small participation bonus, 5-20 tokens)
- ``redemption``            -amount

The ``token_engine.py`` (FILE 052) reconciliation identity is therefore:

    sum(token_circulation_delta) == sum(positive deltas) - sum(redemption amounts)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..utils.hashing import sha256_file
from ..utils.io_utils import read_csv, write_csv_atomic, write_json_atomic
from .schema import MARKETING_CHANNELS, TOKEN_TRANSACTIONS

_TOKEN_TYPES: tuple[str, ...] = (
    "issuance",
    "reward_allocation",
    "redemption",
    "referral_reward",
    "loyalty_participation",
)

_TOKEN_TYPE_PROBS: tuple[float, ...] = (0.20, 0.40, 0.25, 0.10, 0.05)

_TOKEN_AMOUNTS: dict[str, tuple[float, float]] = {
    "issuance": (100.0, 1_000.0),
    "reward_allocation": (10.0, 100.0),
    "redemption": (10.0, 50.0),
    "referral_reward": (50.0, 200.0),
    "loyalty_participation": (5.0, 20.0),
}


def generate(
    *,
    profile: str,
    n_token_transactions: int,
    config: dict,
    rng: np.random.Generator,
    out_dir: Path,
    upstream: dict[str, Path] | None = None,
) -> dict:
    """Generate ``token_transactions.csv`` and return a result descriptor."""
    if upstream is None or "students" not in upstream:
        raise ValueError("token_generator requires upstream['students'].")

    target = int(n_token_transactions)
    if target <= 0:
        raise ValueError(f"n_token_transactions must be positive, got {target}")

    students_df = read_csv(upstream["students"])
    if students_df.empty:
        raise ValueError("Upstream students dataset is empty.")

    n_students = len(students_df)

    # Engagement is guaranteed non-null by the student generator's missingness config.
    engagement = (
        students_df["engagement_score"]
        .astype("Float64")
        .fillna(0.5)
        .astype(float)
        .to_numpy()
    )
    engagement = np.clip(engagement, 0.01, 0.99)

    study_year = (
        students_df["study_year"]
        .astype("Int64")
        .fillna(2)
        .astype(int)
        .to_numpy()
    )

    # Poisson rate chosen so that E[total transactions] == target.
    engagement_sum = float(engagement.sum())
    if engagement_sum <= 0:
        raise ValueError("Total engagement is zero; cannot proportion token transactions.")
    base_rate = target / engagement_sum

    n_per_student = rng.poisson(lam=base_rate * engagement).astype(np.int64)
    student_idx_per_tx = np.repeat(np.arange(n_students), n_per_student)
    n_tx = int(student_idx_per_tx.size)
    if n_tx == 0:
        raise RuntimeError("Token generator produced zero transactions; check engagement inputs.")

    # ---- transaction types -------------------------------------------
    tx_types = rng.choice(_TOKEN_TYPES, size=n_tx, p=_TOKEN_TYPE_PROBS)

    # ---- amounts -----------------------------------------------------
    amounts = np.empty(n_tx, dtype=float)
    for tx_type, (lo, hi) in _TOKEN_AMOUNTS.items():
        mask = tx_types == tx_type
        if mask.any():
            amounts[mask] = rng.uniform(lo, hi, size=int(mask.sum()))
    amounts = np.round(amounts, 4)

    # ---- circulation deltas ------------------------------------------
    deltas = amounts.copy()
    deltas[tx_types == "redemption"] = -amounts[tx_types == "redemption"]

    # ---- reward effectiveness ----------------------------------------
    engagement_per_tx = engagement[student_idx_per_tx]
    year_per_tx = study_year[student_idx_per_tx].astype(float)
    logit = 2.0 * (engagement_per_tx - 0.5) + 0.8 * (3.0 - year_per_tx) / 2.0 - 0.5
    base_eff = 1.0 / (1.0 + np.exp(-logit))
    effectiveness = np.clip(
        base_eff + rng.normal(0.0, 0.05, size=n_tx), 0.0, 1.0
    )
    effectiveness = np.round(effectiveness, 4)

    # ---- participation channel --------------------------------------
    channels = rng.choice(MARKETING_CHANNELS, size=n_tx)

    # ---- referral ids (only for referral_reward) --------------------
    referral_ids = np.array([None] * n_tx, dtype=object)
    ref_mask = tx_types == "referral_reward"
    student_id_array = students_df["student_id"].astype(str).to_numpy()
    for idx in np.where(ref_mask)[0]:
        sid = student_id_array[student_idx_per_tx[idx]]
        suffix = int(rng.integers(100_000, 999_999))
        referral_ids[idx] = f"REF-{sid}-{suffix:06d}"

    # ---- timestamps --------------------------------------------------
    temporal = config.get("temporal", {})
    start_date = pd.Timestamp(temporal.get("start_date", "2023-01-01"))
    end_date = pd.Timestamp(temporal.get("end_date", "2024-12-31"))
    span_seconds = int((end_date - start_date).total_seconds())
    random_seconds = rng.integers(0, span_seconds, size=n_tx)
    timestamps = start_date + pd.to_timedelta(random_seconds, unit="s")

    # ---- ids ---------------------------------------------------------
    university_id_array = students_df["university_id"].astype(str).to_numpy()
    uni_ids = university_id_array[student_idx_per_tx]
    stud_ids = student_id_array[student_idx_per_tx]

    df = pd.DataFrame(
        {
            "university_id": uni_ids,
            "student_id": stud_ids,
            "transaction_type": tx_types,
            "token_amount": amounts,
            "transaction_timestamp": timestamps,
            "token_circulation_delta": deltas,
            "reward_effectiveness": effectiveness,
            "participation_channel": channels,
            "referral_id": referral_ids,
        }
    )

    # Sort by timestamp for natural sequential ids.
    df = df.sort_values("transaction_timestamp", kind="stable").reset_index(drop=True)
    df["token_tx_id"] = [f"TT-{i + 1:07d}" for i in range(len(df))]

    df = df[list(TOKEN_TRANSACTIONS.column_names())]
    for col, dtype in TOKEN_TRANSACTIONS.dtype_map().items():
        df[col] = df[col].astype(dtype)

    out_path = Path(out_dir) / TOKEN_TRANSACTIONS.filename
    write_csv_atomic(df, out_path, float_format="%.6f")

    # ---- metadata ----------------------------------------------------
    type_counts = df["transaction_type"].astype(str).value_counts().to_dict()
    issuance_total = float(
        df.loc[df["transaction_type"] == "issuance", "token_amount"].astype(float).sum()
    )
    redemption_total = float(
        df.loc[df["transaction_type"] == "redemption", "token_amount"].astype(float).sum()
    )
    net_delta = float(df["token_circulation_delta"].astype(float).sum())

    meta = {
        "dataset": "token_transactions",
        "profile": profile,
        "row_count": int(len(df)),
        "columns": list(df.columns),
        "checksum_sha256": sha256_file(out_path),
        "filename": TOKEN_TRANSACTIONS.filename,
        "observed_stats": {
            "type_counts": {str(k): int(v) for k, v in type_counts.items()},
            "total_issuance_tokens": issuance_total,
            "total_redemption_tokens": redemption_total,
            "net_circulation_delta": net_delta,
            "reward_effectiveness_mean": float(
                df["reward_effectiveness"].astype(float).mean()
            ),
            "reward_effectiveness_std": float(
                df["reward_effectiveness"].astype(float).std()
            ),
        },
        "config_fingerprint": {
            "base_rate": float(base_rate),
            "token_type_probs": list(_TOKEN_TYPE_PROBS),
        },
    }
    meta_path = Path(out_dir) / "token_transactions.meta.json"
    write_json_atomic(meta, meta_path)

    return {
        "dataset": "token_transactions",
        "path": str(out_path),
        "row_count": int(len(df)),
        "checksum": meta["checksum_sha256"],
        "metadata_path": str(meta_path),
    }