"""Full-ledger validation: chain, contracts, and anomaly consistency.

Aggregates the following checks and returns a :class:`LedgerReport`:

1. Transaction-layer chain (recomputed hashes).
2. Block-layer chain (header hash linkage).
3. Per-transaction contract/type consistency via
   :func:`src.blockchain.smart_contract.validate_transaction_type`.
4. Anomaly label consistency: ``is_anomaly`` is True iff ``anomaly_type``
   is non-null.
5. Anomaly type membership: every non-null ``anomaly_type`` is one of the
   four declared subtypes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .blockchain import Blockchain, BlockchainError
from .smart_contract import SmartContractError, validate_transaction_type

__all__ = ["LedgerValidator", "LedgerReport", "ValidationIssue"]

_VALID_ANOMALY_TYPES: frozenset[str] = frozenset(
    {"amount_spike", "rapid_succession", "duplicate_hash", "fee_outlier"}
)


@dataclass(frozen=True)
class ValidationIssue:
    code: str
    message: str
    transaction_id: str | None = None
    block_index: int | None = None

    def as_dict(self) -> dict:
        return {
            "code": self.code,
            "message": self.message,
            "transaction_id": self.transaction_id,
            "block_index": self.block_index,
        }


@dataclass
class LedgerReport:
    chain_passed: bool
    n_blocks: int
    n_transactions: int
    issues: list[ValidationIssue] = field(default_factory=list)
    chain_expected_breaks: int = 0
    chain_unexpected_breaks: int = 0

    @property
    def passed(self) -> bool:
        return self.chain_passed and not self.issues

    def as_dict(self) -> dict:
        return {
            "passed": self.passed,
            "chain_passed": self.chain_passed,
            "n_blocks": self.n_blocks,
            "n_transactions": self.n_transactions,
            "chain_expected_breaks": self.chain_expected_breaks,
            "chain_unexpected_breaks": self.chain_unexpected_breaks,
            "n_issues": len(self.issues),
            "issues": [i.as_dict() for i in self.issues],
        }


class LedgerValidator:
    """Runs every ledger-level check and returns a structured report."""

    def __init__(self, blockchain: Blockchain) -> None:
        self._blockchain = blockchain

    @classmethod
    def from_csv(cls, path: str | Path) -> "LedgerValidator":
        try:
            return cls(Blockchain.from_csv(path))
        except BlockchainError as exc:
            raise BlockchainError(f"Could not load ledger from {path}: {exc}") from exc

    def validate(self) -> LedgerReport:
        verification = self._blockchain.verify()
        chain_passed = verification.passed
        issues: list[ValidationIssue] = []

        for tx in self._blockchain.transactions:
            # 1. Contract-type consistency
            try:
                validate_transaction_type(tx.smart_contract_id, tx.transaction_type)
            except SmartContractError as exc:
                issues.append(
                    ValidationIssue(
                        code="contract_type_mismatch",
                        message=str(exc),
                        transaction_id=tx.transaction_id,
                    )
                )

            # 2. Anomaly-label consistency
            if tx.is_anomaly and tx.anomaly_type is None:
                issues.append(
                    ValidationIssue(
                        code="anomaly_missing_type",
                        message="is_anomaly=True but anomaly_type is null.",
                        transaction_id=tx.transaction_id,
                    )
                )
            if (not tx.is_anomaly) and tx.anomaly_type is not None:
                issues.append(
                    ValidationIssue(
                        code="anomaly_unexpected_type",
                        message="anomaly_type non-null but is_anomaly=False.",
                        transaction_id=tx.transaction_id,
                    )
                )

            # 3. Anomaly type membership
            if tx.anomaly_type is not None and tx.anomaly_type not in _VALID_ANOMALY_TYPES:
                issues.append(
                    ValidationIssue(
                        code="anomaly_unknown_type",
                        message=f"Unknown anomaly_type '{tx.anomaly_type}'.",
                        transaction_id=tx.transaction_id,
                    )
                )

        return LedgerReport(
            chain_passed=chain_passed,
            n_blocks=verification.n_blocks,
            n_transactions=verification.n_transactions,
            issues=issues,
            chain_expected_breaks=verification.transaction_layer.expected_breaks,
            chain_unexpected_breaks=verification.transaction_layer.unexpected_breaks,
        )