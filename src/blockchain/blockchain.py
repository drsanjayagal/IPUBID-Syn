"""Blockchain container: reconstructs blocks from a CSV or DataFrame.

Two-layer verification
----------------------
1. **Transaction-level chain.** Each transaction's ``previous_block_hash`` is
   checked against the preceding transaction's ``transaction_hash``. This is
   the chain the CSV directly supports and the one E3 uses.

2. **Block-level chain.** Transactions are grouped by ``block_number``; each
   block's header hash (from :class:`Block`) is verified against the header
   hash recorded as the first transaction of the next block.

The ``duplicate_hash`` anomalies introduced by the generator appear as
expected breaks in layer 1 only. Layer 2 remains consistent because
duplicate-hash rows still contribute their stored hash to the block Merkle
root; only recomputation against the canonical payload reveals the tamper.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from ..utils.io_utils import read_csv
from .block import Block
from .transaction import GENESIS_HASH, Transaction

__all__ = [
    "Blockchain",
    "BlockchainError",
    "ChainVerification",
    "VerificationResult",
]


class BlockchainError(ValueError):
    """Raised when the blockchain cannot be loaded or is structurally invalid."""


@dataclass(frozen=True)
class VerificationResult:
    """Result of a single-layer verification."""

    layer: str
    total_items: int
    expected_breaks: int
    unexpected_breaks: int
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return self.unexpected_breaks == 0

    def as_dict(self) -> dict[str, Any]:
        return {
            "layer": self.layer,
            "total_items": self.total_items,
            "expected_breaks": self.expected_breaks,
            "unexpected_breaks": self.unexpected_breaks,
            "passed": self.passed,
            "details": dict(self.details),
        }


@dataclass(frozen=True)
class ChainVerification:
    """Aggregate verification result across both layers."""

    transaction_layer: VerificationResult
    block_layer: VerificationResult
    n_blocks: int
    n_transactions: int

    @property
    def passed(self) -> bool:
        return self.transaction_layer.passed and self.block_layer.passed

    def as_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "n_blocks": self.n_blocks,
            "n_transactions": self.n_transactions,
            "transaction_layer": self.transaction_layer.as_dict(),
            "block_layer": self.block_layer.as_dict(),
        }


def _row_to_transaction(row: pd.Series) -> Transaction:
    sid = row["student_id"]
    sid = None if pd.isna(sid) else str(sid)
    # IMPORTANT: we pass ``pd.Timestamp(...)`` directly, without
    # ``.to_pydatetime()``. Python ``datetime`` is microsecond-precision and
    # would truncate the nanoseconds that were stored in the CSV. Since the
    # transaction hash includes ``transaction_timestamp.isoformat()``, that
    # truncation would make every recomputed hash differ from the stored one.
    return Transaction(
        transaction_id=str(row["transaction_id"]),
        university_id=str(row["university_id"]),
        student_id=sid,
        wallet_id=str(row["wallet_id"]),
        transaction_type=str(row["transaction_type"]),
        transaction_amount=float(row["transaction_amount"]),
        transaction_timestamp=pd.Timestamp(row["transaction_timestamp"]),
        block_number=int(row["block_number"]),
        smart_contract_id=str(row["smart_contract_id"]),
        transaction_fee=float(row["transaction_fee"]),
        transaction_hash=str(row["transaction_hash"]),
        previous_block_hash=str(row["previous_block_hash"]),
        transaction_status=str(row["transaction_status"]),
        is_anomaly=bool(row["is_anomaly"]) if not pd.isna(row["is_anomaly"]) else False,
        anomaly_type=None if pd.isna(row["anomaly_type"]) else str(row["anomaly_type"]),
    )


class Blockchain:
    """A reconstructed blockchain from a transaction set."""

    def __init__(self, transactions: list[Transaction]) -> None:
        if not transactions:
            raise BlockchainError("Cannot construct a Blockchain from zero transactions.")
        self._transactions = list(transactions)
        self._blocks: dict[int, Block] = self._build_blocks()

    # ---- construction -----------------------------------------------------

    @classmethod
    def from_csv(cls, path: str | Path) -> "Blockchain":
        df = read_csv(path, parse_dates=["transaction_timestamp"])
        if df.empty:
            raise BlockchainError(f"CSV is empty: {path}")
        df = df.sort_values(
            ["block_number", "transaction_timestamp"], kind="stable"
        ).reset_index(drop=True)
        txs = [_row_to_transaction(row) for _, row in df.iterrows()]
        return cls(txs)

    @classmethod
    def from_dataframe(cls, df: pd.DataFrame) -> "Blockchain":
        df = df.copy()
        df["transaction_timestamp"] = pd.to_datetime(df["transaction_timestamp"])
        df = df.sort_values(
            ["block_number", "transaction_timestamp"], kind="stable"
        ).reset_index(drop=True)
        txs = [_row_to_transaction(row) for _, row in df.iterrows()]
        return cls(txs)

    def _build_blocks(self) -> dict[int, Block]:
        by_number: dict[int, list[Transaction]] = {}
        for tx in self._transactions:
            by_number.setdefault(tx.block_number, []).append(tx)

        blocks: dict[int, Block] = {}
        prev_header = GENESIS_HASH
        for idx in sorted(by_number):
            block = Block(
                index=idx,
                previous_hash=prev_header,
                transactions=by_number[idx],
            )
            block.finalize()
            blocks[idx] = block
            prev_header = block.header_hash
        return blocks

    # ---- accessors --------------------------------------------------------

    @property
    def blocks(self) -> dict[int, Block]:
        return dict(self._blocks)

    @property
    def transactions(self) -> list[Transaction]:
        return list(self._transactions)

    @property
    def n_blocks(self) -> int:
        return len(self._blocks)

    @property
    def n_transactions(self) -> int:
        return len(self._transactions)

    def get_block(self, index: int) -> Block:
        if index not in self._blocks:
            raise BlockchainError(f"Unknown block index {index}.")
        return self._blocks[index]

    def transactions_for_university(self, university_id: str) -> list[Transaction]:
        return [t for t in self._transactions if t.university_id == university_id]

    # ---- verification -----------------------------------------------------

    def verify(self) -> ChainVerification:
        """Recompute both layers and return a structured verification report."""
        tx_layer = self._verify_transaction_chain()
        block_layer = self._verify_block_chain()
        return ChainVerification(
            transaction_layer=tx_layer,
            block_layer=block_layer,
            n_blocks=self.n_blocks,
            n_transactions=self.n_transactions,
        )

    def _verify_transaction_chain(self) -> VerificationResult:
        expected_dup_breaks = 0
        unexpected_breaks = 0
        prev_hash = GENESIS_HASH

        for tx in self._transactions:
            # previous_block_hash linkage check
            if tx.previous_block_hash != prev_hash:
                unexpected_breaks += 1

            # Hash recomputation check
            recomputed = tx.compute_hash(prev_hash)
            if recomputed != tx.transaction_hash:
                if tx.anomaly_type == "duplicate_hash":
                    expected_dup_breaks += 1
                else:
                    unexpected_breaks += 1

            prev_hash = tx.transaction_hash

        return VerificationResult(
            layer="transaction",
            total_items=self.n_transactions,
            expected_breaks=expected_dup_breaks,
            unexpected_breaks=unexpected_breaks,
            details={
                "genesis_hash": GENESIS_HASH,
                "declared_duplicate_hash_rows": sum(
                    1 for t in self._transactions if t.anomaly_type == "duplicate_hash"
                ),
            },
        )

    def _verify_block_chain(self) -> VerificationResult:
        prev_header = GENESIS_HASH
        unexpected = 0
        for idx in sorted(self._blocks):
            block = self._blocks[idx]
            if block.previous_hash != prev_header:
                unexpected += 1
            recomputed = block.compute_header_hash()
            if recomputed != block.header_hash:
                unexpected += 1
            prev_header = block.header_hash
        return VerificationResult(
            layer="block",
            total_items=self.n_blocks,
            expected_breaks=0,
            unexpected_breaks=unexpected,
        )