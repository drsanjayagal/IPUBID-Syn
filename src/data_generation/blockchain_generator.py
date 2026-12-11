"""Dataset D — synthetic blockchain transactions with a verifiable hash chain.

Chain structure
---------------
Transactions are sorted by (timestamp, creation_index) and assigned to blocks
of ``transactions_per_block_mean`` (from config). The chain rule is:

    transaction_hash = chain_hash(previous_link, canonical_payload)

where ``previous_link`` is the ``transaction_hash`` of the previous transaction
in global sorted order, or the genesis constant ``"0" * 64`` for the first
transaction. The ``previous_block_hash`` column stores ``previous_link``
verbatim.

``duplicate_hash`` anomalies deliberately overwrite the transaction hash with
a hash from an earlier non-anomalous transaction. Because subsequent
transactions continue to chain off the *overwritten* hash, the chain remains
internally consistent from the next transaction onward; only the tampered
transaction fails hash recomputation. This is the intended detection signal for
``ledger_validator.py``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..utils.hashing import canonical_json, chain_hash, sha256_file, sha256_hex_str
from ..utils.io_utils import read_csv, write_csv_atomic, write_json_atomic
from .schema import BLOCKCHAIN_TRANSACTIONS

# ---------------------------------------------------------------------------
# Categorical constants — kept aligned with the schema vocabulary.
# ---------------------------------------------------------------------------

_AMOUNT_RANGES: dict[str, tuple[float, float]] = {
    "tuition_payment": (50_000.0, 300_000.0),
    "token_issuance": (100.0, 10_000.0),
    "token_redemption": (10.0, 1_000.0),
    "scholarship_disbursement": (10_000.0, 100_000.0),
    "fee_refund": (5_000.0, 50_000.0),
    "loyalty_reward": (100.0, 2_000.0),
}

_CONTRACT_BY_TYPE: dict[str, str] = {
    "tuition_payment": "SC-TUITION",
    "token_issuance": "SC-TOKEN-ISS",
    "token_redemption": "SC-TOKEN-RED",
    "scholarship_disbursement": "SC-SCHOLAR",
    "fee_refund": "SC-REFUND",
    "loyalty_reward": "SC-LOYALTY",
}

_TX_TYPE_PROBS: tuple[float, ...] = (0.35, 0.20, 0.15, 0.10, 0.10, 0.10)
_STATUS_PROBS: tuple[float, ...] = (0.97, 0.02, 0.01)
_GENESIS_HASH = "0" * 64


def _wallet_id(university_id: str, student_id: str | None) -> str:
    if student_id is None:
        tail = university_id.split("-")[-1]
        return f"W-INST-{tail}"
    return "W-" + sha256_hex_str(f"{university_id}|{student_id}")[:12]


def _sample_tx_type(rng: np.random.Generator, tx_types: list[str]) -> str:
    # tx_types is expected in the canonical six-value order; probabilities
    # match _TX_TYPE_PROBS.
    probs = _TX_TYPE_PROBS[: len(tx_types)]
    total = float(sum(probs))
    probs = tuple(p / total for p in probs)
    return str(rng.choice(tx_types, p=probs))


def _sample_amount(tx_type: str, rng: np.random.Generator) -> float:
    lo, hi = _AMOUNT_RANGES.get(tx_type, (100.0, 10_000.0))
    return float(rng.uniform(lo, hi))


def _sample_fee(amount: float, fee_range: tuple[float, float], rng: np.random.Generator) -> float:
    frac = float(rng.uniform(fee_range[0], fee_range[1]))
    return float(amount * frac)


def _make_regular_tx(
    rng: np.random.Generator,
    student_ids: np.ndarray,
    student_unis: np.ndarray,
    universities: np.ndarray,
    tx_types: list[str],
    fee_range: tuple[float, float],
    start_date: pd.Timestamp,
    span_days: int,
) -> dict:
    """Build one non-anomalous transaction record (no id / hash yet)."""
    if student_ids.size > 0 and rng.random() < 0.85:
        idx = int(rng.integers(0, student_ids.size))
        student_id: str | None = str(student_ids[idx])
        university_id: str = str(student_unis[idx])
    else:
        u_idx = int(rng.integers(0, universities.size))
        student_id = None
        university_id = str(universities[u_idx])

    tx_type = _sample_tx_type(rng, tx_types)
    amount = _sample_amount(tx_type, rng)
    fee = _sample_fee(amount, fee_range, rng)
    days = float(rng.uniform(0.0, span_days))
    ts = start_date + pd.Timedelta(days=days)
    status = str(rng.choice(["success", "failed", "pending"], p=_STATUS_PROBS))

    return {
        "student_id": student_id,
        "university_id": university_id,
        "wallet_id": _wallet_id(university_id, student_id),
        "transaction_type": tx_type,
        "transaction_amount": amount,
        "transaction_timestamp": ts,
        "smart_contract_id": _CONTRACT_BY_TYPE.get(tx_type, "SC-GENERIC"),
        "transaction_fee": fee,
        "transaction_status": status,
        "is_anomaly": False,
        "anomaly_type": None,
        "_creation_idx": 0,  # placeholder; overwritten before sort
    }


def _make_rapid_group(
    rng: np.random.Generator,
    student_ids: np.ndarray,
    student_unis: np.ndarray,
    tx_types: list[str],
    fee_range: tuple[float, float],
    start_date: pd.Timestamp,
    span_days: int,
    group_size: int,
) -> list[dict]:
    """Build a same-wallet burst of `group_size` transactions within 60 s."""
    idx = int(rng.integers(0, student_ids.size))
    student_id = str(student_ids[idx])
    university_id = str(student_unis[idx])
    wallet = _wallet_id(university_id, student_id)

    base_days = float(rng.uniform(0.0, span_days))
    base_ts = start_date + pd.Timedelta(days=base_days)

    group: list[dict] = []
    for _ in range(group_size):
        offset_seconds = float(rng.uniform(0.0, 60.0))
        ts = base_ts + pd.Timedelta(seconds=offset_seconds)
        tx_type = _sample_tx_type(rng, tx_types)
        amount = _sample_amount(tx_type, rng)
        fee = _sample_fee(amount, fee_range, rng)
        group.append(
            {
                "student_id": student_id,
                "university_id": university_id,
                "wallet_id": wallet,
                "transaction_type": tx_type,
                "transaction_amount": amount,
                "transaction_timestamp": ts,
                "smart_contract_id": _CONTRACT_BY_TYPE.get(tx_type, "SC-GENERIC"),
                "transaction_fee": fee,
                "transaction_status": "success",
                "is_anomaly": True,
                "anomaly_type": "rapid_succession",
                "_creation_idx": 0,
            }
        )
    return group


def _tx_payload(tx: dict) -> str:
    """Return the canonical payload used to compute this transaction's hash.

    All float fields are rounded to **6 decimal places**, matching the CSV
    write format declared by ``write_csv_atomic(..., float_format="%.6f")``.
    If the payload and the persisted CSV disagree on float precision, the
    hash recomputed at validation time will not match the stored hash.
    Prior versions rounded ``fee`` to 8 decimals while writing to 6,
    producing a mismatch on every transaction.
    """
    sid = tx["student_id"] if tx["student_id"] is not None else ""
    return canonical_json(
        {
            "tid": tx["transaction_id"],
            "uid": tx["university_id"],
            "sid": sid,
            "type": tx["transaction_type"],
            "amount": round(float(tx["transaction_amount"]), 6),
            "block": int(tx["block_number"]),
            "sc": tx["smart_contract_id"],
            "fee": round(float(tx["transaction_fee"]), 6),
            "status": tx["transaction_status"],
            "ts": tx["transaction_timestamp"].isoformat(),
        }
    )


def generate(
    *,
    profile: str,
    n_transactions: int,
    config: dict,
    rng: np.random.Generator,
    out_dir: Path,
    upstream: dict[str, Path] | None = None,
) -> dict:
    """Generate ``blockchain_transactions.csv`` and return a result descriptor."""
    if upstream is None or "universities" not in upstream:
        raise ValueError("blockchain_generator requires upstream['universities'].")
    if "students" not in upstream:
        raise ValueError("blockchain_generator requires upstream['students'].")

    n_total = int(n_transactions)
    if n_total <= 0:
        raise ValueError(f"n_transactions must be positive, got {n_total}")

    universities_df = read_csv(upstream["universities"])
    students_df = read_csv(upstream["students"])

    if universities_df.empty or students_df.empty:
        raise ValueError("Upstream universities or students dataset is empty.")

    # ---- configuration -------------------------------------------------
    bc_cfg = config.get("blockchain", {})
    tx_types = list(bc_cfg.get("transaction_types", list(_AMOUNT_RANGES)))
    fee_lo, fee_hi = bc_cfg.get("fee_range", [0.0001, 0.005])
    fee_range = (float(fee_lo), float(fee_hi))
    tx_per_block = max(1, int(bc_cfg.get("transactions_per_block_mean", 250)))

    anom_cfg = config.get("anomalies", {}).get("blockchain", {})
    anomaly_rate = float(anom_cfg.get("rate", 0.02))
    type_weights = anom_cfg.get(
        "types",
        {"amount_spike": 0.40, "rapid_succession": 0.25,
         "duplicate_hash": 0.15, "fee_outlier": 0.20},
    )

    temporal = config.get("temporal", {})
    start_date = pd.Timestamp(temporal.get("start_date", "2023-01-01"))
    end_date = pd.Timestamp(temporal.get("end_date", "2024-12-31"))
    span_days = max(1, int((end_date - start_date).days))

    # ---- counts --------------------------------------------------------
    n_anomaly = int(round(n_total * anomaly_rate))
    n_normal = n_total - n_anomaly

    n_amount_spike = int(round(n_anomaly * float(type_weights.get("amount_spike", 0.40))))
    n_rapid_target = int(round(n_anomaly * float(type_weights.get("rapid_succession", 0.25))))
    n_fee_outlier = int(round(n_anomaly * float(type_weights.get("fee_outlier", 0.20))))

    n_rapid_groups = max(0, n_rapid_target // 3)
    n_rapid_succession = n_rapid_groups * 3
    n_duplicate_hash = n_anomaly - n_amount_spike - n_fee_outlier - n_rapid_succession
    if n_duplicate_hash < 0:
        n_duplicate_hash = 0
    n_regular = n_normal + n_amount_spike + n_fee_outlier + n_duplicate_hash
    # adjust so that regular + rapid matches the profile target
    correction = n_total - (n_regular + n_rapid_succession)
    n_regular += correction
    if n_regular < 0:
        raise RuntimeError(
            f"Anomaly budget exceeds total: regular={n_regular}, rapid={n_rapid_succession}."
        )

    # ---- student / university arrays ----------------------------------
    student_ids_arr = students_df["student_id"].astype(str).to_numpy()
    student_unis_arr = students_df["university_id"].astype(str).to_numpy()
    universities_arr = universities_df["university_id"].astype(str).to_numpy()

    # ---- generate regular + rapid -------------------------------------
    all_txs: list[dict] = []
    for _ in range(n_regular):
        all_txs.append(
            _make_regular_tx(
                rng, student_ids_arr, student_unis_arr, universities_arr,
                tx_types, fee_range, start_date, span_days,
            )
        )
    for _ in range(n_rapid_groups):
        all_txs.extend(
            _make_rapid_group(
                rng, student_ids_arr, student_unis_arr,
                tx_types, fee_range, start_date, span_days, group_size=3,
            )
        )

    # ---- mutate amount_spike and fee_outlier --------------------------
    # We pick distinct positions among the first len(regular_part) records.
    regular_part = [tx for tx in all_txs if not tx["is_anomaly"]]
    n_regular_part = len(regular_part)

    positions = rng.permutation(n_regular_part)
    i = 0
    for _ in range(n_amount_spike):
        tx = regular_part[int(positions[i])]
        tx["transaction_amount"] = float(tx["transaction_amount"] * rng.uniform(3.0, 8.0))
        tx["is_anomaly"] = True
        tx["anomaly_type"] = "amount_spike"
        i += 1
    for _ in range(n_fee_outlier):
        tx = regular_part[int(positions[i])]
        tx["transaction_fee"] = float(tx["transaction_fee"] * rng.uniform(5.0, 20.0))
        tx["is_anomaly"] = True
        tx["anomaly_type"] = "fee_outlier"
        i += 1
    duplicate_targets: set[int] = set()
    for _ in range(n_duplicate_hash):
        tx = regular_part[int(positions[i])]
        tx["_will_be_duplicate"] = True
        duplicate_targets.add(id(tx))
        i += 1

    # ---- sort and assign ids + block numbers --------------------------
    for cidx, tx in enumerate(all_txs):
        tx["_creation_idx"] = cidx
    all_txs.sort(key=lambda t: (t["transaction_timestamp"], t["_creation_idx"]))

    for i, tx in enumerate(all_txs):
        tx["transaction_id"] = f"TX-{i + 1:08d}"
        tx["block_number"] = i // tx_per_block

    # ---- hash chain ---------------------------------------------------
    previous_hash = _GENESIS_HASH
    valid_hashes: list[str] = []
    for tx in all_txs:
        tx["previous_block_hash"] = previous_hash
        if id(tx) in duplicate_targets and valid_hashes:
            src = valid_hashes[int(rng.integers(0, len(valid_hashes)))]
            tx["transaction_hash"] = src
            tx["is_anomaly"] = True
            tx["anomaly_type"] = "duplicate_hash"
        else:
            payload = _tx_payload(tx)
            tx["transaction_hash"] = chain_hash(previous_hash, payload)
            valid_hashes.append(tx["transaction_hash"])
        previous_hash = tx["transaction_hash"]

    # ---- clean up and write -------------------------------------------
    for tx in all_txs:
        tx.pop("_creation_idx", None)
        tx.pop("_will_be_duplicate", None)

    df = pd.DataFrame.from_records(all_txs)
    df = df[list(BLOCKCHAIN_TRANSACTIONS.column_names())]

    for col, dtype in BLOCKCHAIN_TRANSACTIONS.dtype_map().items():
        df[col] = df[col].astype(dtype)

    out_path = Path(out_dir) / BLOCKCHAIN_TRANSACTIONS.filename
    write_csv_atomic(df, out_path, float_format="%.6f")

    # ---- metadata -----------------------------------------------------
    type_counts = df["anomaly_type"].astype("string").fillna("").value_counts().to_dict()
    type_counts.pop("", None)
    observed_anomaly_rate = float(
        df["is_anomaly"].astype("Float64").astype(float).mean()
    )
    meta = {
        "dataset": "blockchain_transactions",
        "profile": profile,
        "row_count": int(len(df)),
        "columns": list(df.columns),
        "checksum_sha256": sha256_file(out_path),
        "filename": BLOCKCHAIN_TRANSACTIONS.filename,
        "chain_parameters": {
            "transactions_per_block": tx_per_block,
            "genesis_hash": _GENESIS_HASH,
        },
        "observed_stats": {
            "anomaly_rate": observed_anomaly_rate,
            "target_anomaly_rate": anomaly_rate,
            "anomaly_type_counts": {str(k): int(v) for k, v in type_counts.items()},
            "n_transactions": int(len(df)),
            "n_blocks": int(df["block_number"].nunique()),
        },
        "config_fingerprint": {
            "fee_range": list(fee_range),
            "type_weights": type_weights,
        },
    }
    meta_path = Path(out_dir) / "blockchain_transactions.meta.json"
    write_json_atomic(meta, meta_path)

    return {
        "dataset": "blockchain_transactions",
        "path": str(out_path),
        "row_count": int(len(df)),
        "checksum": meta["checksum_sha256"],
        "metadata_path": str(meta_path),
    }