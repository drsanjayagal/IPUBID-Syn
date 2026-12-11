"""Blockchain simulation layer.

Modules
-------
- :mod:`src.blockchain.transaction` — :class:`Transaction` dataclass
- :mod:`src.blockchain.block` — :class:`Block` dataclass and Merkle root
- :mod:`src.blockchain.blockchain` — :class:`Blockchain` container and verifier
- :mod:`src.blockchain.smart_contract` — contract-type validation
- :mod:`src.blockchain.ledger_validator` — full-ledger verification report
- :mod:`src.blockchain.integrity_checker` — checksum, FK, duplicate, temporal

Import order below reflects dependencies: transaction -> block -> blockchain
-> smart_contract -> ledger_validator -> integrity_checker.
"""

from __future__ import annotations

from .transaction import Transaction, TransactionError, GENESIS_HASH
from .block import Block, BlockError
from .blockchain import Blockchain, BlockchainError, ChainVerification, VerificationResult
from .smart_contract import (
    ContractType,
    SmartContractError,
    contract_for,
    validate_transaction_type,
)
from .ledger_validator import LedgerValidator, LedgerReport, ValidationIssue
from .integrity_checker import IntegrityChecker, IntegrityReport

__all__ = [
    # transactions
    "Transaction",
    "TransactionError",
    "GENESIS_HASH",
    # blocks
    "Block",
    "BlockError",
    # chain
    "Blockchain",
    "BlockchainError",
    "ChainVerification",
    "VerificationResult",
    # contracts
    "ContractType",
    "SmartContractError",
    "contract_for",
    "validate_transaction_type",
    # validators
    "LedgerValidator",
    "LedgerReport",
    "ValidationIssue",
    # integrity
    "IntegrityChecker",
    "IntegrityReport",
]