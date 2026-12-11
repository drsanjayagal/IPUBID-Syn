"""Block container with Merkle root and header hash.

The CSV schema does not persist a separate block header table, so block
objects are reconstructed at runtime from the transactions that share the same
``block_number``. This means:

- ``previous_hash`` is the *header hash* of the previous block, computed
  deterministically from that block's contents.
- The block-level chain is verified end-to-end by the
  :mod:`src.blockchain.blockchain` module.

Merkle root is computed by the standard pairwise SHA-256 algorithm; odd tails
are promoted to the next level unchanged (Bitcoin convention).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from datetime import datetime, timezone

from ..utils.hashing import chain_hash, sha256_hex_str
from .transaction import GENESIS_HASH, Transaction

__all__ = ["Block", "BlockError"]


class BlockError(ValueError):
    """Raised when a block cannot be constructed or verified."""


@dataclass(slots=True)
class Block:
    """One block containing an ordered list of transactions."""

    index: int
    previous_hash: str
    transactions: list[Transaction] = field(default_factory=list)
    timestamp: datetime | None = None
    header_hash: str = ""

    def __post_init__(self) -> None:
        if self.index < 0:
            raise BlockError(f"block index must be >= 0, got {self.index}.")
        if self.timestamp is None and self.transactions:
            # Default timestamp = latest member timestamp.
            self.timestamp = max(t.transaction_timestamp for t in self.transactions)
        if self.timestamp is None:
            self.timestamp = datetime.now(timezone.utc)
        if self.timestamp.tzinfo is None:
            self.timestamp = self.timestamp.replace(tzinfo=timezone.utc)

    # ---- Merkle root -----------------------------------------------------

    def merkle_root(self) -> str:
        """Return the Merkle root of the block's transaction hashes."""
        if not self.transactions:
            return sha256_hex_str("")
        level = [t.transaction_hash for t in self.transactions]
        while len(level) > 1:
            next_level: list[str] = []
            for i in range(0, len(level) - 1, 2):
                next_level.append(sha256_hex_str(level[i] + level[i + 1]))
            if len(level) % 2 == 1:
                next_level.append(level[-1])
            level = next_level
        return level[0]

    # ---- header hash -----------------------------------------------------

    def compute_header_hash(self) -> str:
        """Return the header hash of this block."""
        payload = (
            f"{self.index}|{self.previous_hash}|{self.merkle_root()}|"
            f"{self.timestamp.isoformat()}|{len(self.transactions)}"
        )
        return sha256_hex_str(payload)

    def finalize(self) -> "Block":
        """Compute the header hash and return ``self`` for chaining."""
        self.header_hash = self.compute_header_hash()
        return self

    # ---- interop ---------------------------------------------------------

    def transaction_hashes(self) -> list[str]:
        return [t.transaction_hash for t in self.transactions]

    def as_dict(self) -> dict:
        return {
            "index": self.index,
            "previous_hash": self.previous_hash,
            "header_hash": self.header_hash,
            "merkle_root": self.merkle_root(),
            "timestamp": self.timestamp.isoformat() if self.timestamp else None,
            "n_transactions": len(self.transactions),
            "transaction_ids": [t.transaction_id for t in self.transactions],
        }