"""Transaction dataclass and hash computation.

The hash of a transaction is defined as:

    transaction_hash = chain_hash(previous_block_hash, canonical_payload)

where ``canonical_payload`` is produced by
:func:`src.data_generation.blockchain_generator._tx_payload`. The delegation to
the generator's payload function is deliberate: it is the single source of
truth for transaction serialization across the project, so the validator (which
recomputes hashes from the CSV) and the runtime simulator (which hashes on
write) are guaranteed to agree bit-for-bit — **provided that both sides
preserve timestamp precision and tz-awareness identically**.

Timestamp handling
------------------
:attr:`Transaction.transaction_timestamp` is preserved exactly as supplied:

- No nanosecond truncation (a ``pandas.Timestamp`` retains nanoseconds).
- No tz normalization. A tz-naive datetime stays tz-naive; a tz-aware one
  stays tz-aware.

This is what allows a transaction to be round-tripped through CSV and have
its hash reproduce exactly. Prior versions normalized tzinfo to UTC inside
``__post_init__``, which changed ``.isoformat()`` from ``"...123456789"``
(the format the generator produces) to ``"...123456789+00:00"``, breaking
verification for every non-duplicate-hash transaction.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any

from ..utils.hashing import chain_hash

__all__ = ["Transaction", "TransactionError", "GENESIS_HASH"]

GENESIS_HASH: str = "0" * 64


class TransactionError(ValueError):
    """Raised when a transaction payload is malformed or a hash check fails."""


@dataclass(slots=True)
class Transaction:
    """One simulated blockchain transaction."""

    transaction_id: str
    university_id: str
    student_id: str | None
    wallet_id: str
    transaction_type: str
    transaction_amount: float
    transaction_timestamp: datetime
    block_number: int
    smart_contract_id: str
    transaction_fee: float
    transaction_hash: str = ""
    previous_block_hash: str = GENESIS_HASH
    transaction_status: str = "success"
    is_anomaly: bool = False
    anomaly_type: str | None = None

    # ---- validation -------------------------------------------------------

    def __post_init__(self) -> None:
        if not self.transaction_id:
            raise TransactionError("transaction_id must be non-empty.")
        if not self.university_id:
            raise TransactionError("university_id must be non-empty.")
        if not self.wallet_id:
            raise TransactionError("wallet_id must be non-empty.")
        if self.transaction_amount < 0:
            raise TransactionError(
                f"{self.transaction_id}: negative amount {self.transaction_amount}."
            )
        if self.transaction_fee < 0:
            raise TransactionError(
                f"{self.transaction_id}: negative fee {self.transaction_fee}."
            )
        if self.block_number < 0:
            raise TransactionError(
                f"{self.transaction_id}: negative block_number {self.block_number}."
            )
        if not isinstance(self.transaction_timestamp, datetime):
            raise TransactionError(
                f"{self.transaction_id}: timestamp must be datetime, "
                f"got {type(self.transaction_timestamp).__name__}."
            )
        # NOTE: we deliberately do NOT normalize tzinfo here.
        #
        # ``compute_hash`` serializes this timestamp via ``.isoformat()``.
        # A tz-naive ISO string ends without an offset; a tz-aware one ends
        # with ``+00:00``. Generation-time timestamps are tz-naive, so
        # normalizing to UTC would break every round-tripped transaction.
        # We preserve whatever the caller supplied. Callers who pass a
        # tz-aware datetime get a tz-aware hash, which is internally
        # consistent as long as verification uses the same tz-aware datetime.

    # ---- hashing ----------------------------------------------------------

    def compute_hash(self, previous_hash: str = GENESIS_HASH) -> str:
        """Return this transaction's hash, linked to ``previous_hash``.

        Delegates the payload serialization to the generator's
        ``_tx_payload`` function so that the CSV, the validator, and this
        class all hash identically.
        """
        from ..data_generation.blockchain_generator import _tx_payload

        payload = _tx_payload(
            {
                "transaction_id": self.transaction_id,
                "university_id": self.university_id,
                "student_id": self.student_id,
                "transaction_type": self.transaction_type,
                "transaction_amount": self.transaction_amount,
                "block_number": self.block_number,
                "smart_contract_id": self.smart_contract_id,
                "transaction_fee": self.transaction_fee,
                "transaction_status": self.transaction_status,
                "transaction_timestamp": _as_pandas_timestamp(
                    self.transaction_timestamp
                ),
            }
        )
        return chain_hash(previous_hash, payload)

    # ---- interop ----------------------------------------------------------

    def to_record(self) -> dict[str, Any]:
        """Return a CSV-shaped dict for this transaction."""
        return {
            "transaction_id": self.transaction_id,
            "university_id": self.university_id,
            "student_id": self.student_id,
            "wallet_id": self.wallet_id,
            "transaction_type": self.transaction_type,
            "transaction_amount": self.transaction_amount,
            "transaction_timestamp": self.transaction_timestamp,
            "block_number": self.block_number,
            "smart_contract_id": self.smart_contract_id,
            "transaction_fee": self.transaction_fee,
            "transaction_hash": self.transaction_hash,
            "previous_block_hash": self.previous_block_hash,
            "transaction_status": self.transaction_status,
            "is_anomaly": self.is_anomaly,
            "anomaly_type": self.anomaly_type,
        }


def _as_pandas_timestamp(dt: datetime):
    """Convert ``datetime`` to ``pandas.Timestamp`` for payload parity.

    If ``dt`` is already a ``pandas.Timestamp``, this returns it unchanged
    (preserving nanoseconds). If it is a plain ``datetime``, ``pd.Timestamp``
    preserves whatever precision that object had (microseconds at most).
    """
    import pandas as pd

    return pd.Timestamp(dt)