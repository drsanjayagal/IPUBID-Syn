"""Tests for the blockchain simulation layer."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pytest

from src.blockchain.block import Block
from src.blockchain.blockchain import Blockchain
from src.blockchain.integrity_checker import IntegrityChecker
from src.blockchain.ledger_validator import LedgerValidator
from src.blockchain.smart_contract import (
    ContractType,
    SmartContractError,
    contract_for,
    validate_transaction_type,
)
from src.blockchain.transaction import GENESIS_HASH, Transaction
from src.data_generation.blockchain_generator import _tx_payload
from src.utils.hashing import chain_hash
from src.utils.paths import resolve


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_tx(
    tid: str,
    uid: str = "U-0001",
    sid: str | None = "S-000001",
    amount: float = 1000.0,
    block: int = 0,
    ts: datetime | None = None,
    prev_hash: str = GENESIS_HASH,
) -> Transaction:
    if ts is None:
        ts = datetime(2023, 6, 1, 12, 0, 0, tzinfo=timezone.utc)
    wallet = (
        "W-INST-0001" if sid is None
        else "W-" + __import__("hashlib").sha256(f"{uid}|{sid}".encode()).hexdigest()[:12]
    )
    return Transaction(
        transaction_id=tid,
        university_id=uid,
        student_id=sid,
        wallet_id=wallet,
        transaction_type="tuition_payment",
        transaction_amount=amount,
        transaction_timestamp=ts,
        block_number=block,
        smart_contract_id="SC-TUITION",
        transaction_fee=1.0,
        transaction_hash="",  # set by caller
        previous_block_hash=prev_hash,
    )


def _chain_three_txs() -> list[Transaction]:
    """Build three linked transactions."""
    txs: list[Transaction] = []
    prev = GENESIS_HASH
    for i in range(3):
        tx = _make_tx(tid=f"TX-{i+1}", block=0)
        tx.previous_block_hash = prev
        tx.transaction_hash = tx.compute_hash(prev)
        txs.append(tx)
        prev = tx.transaction_hash
    return txs


# ---------------------------------------------------------------------------
# Hashing determinism
# ---------------------------------------------------------------------------

def test_transaction_hash_is_64_hex():
    tx = _make_tx("TX-1")
    h = tx.compute_hash()
    assert len(h) == 64
    assert all(c in "0123456789abcdef" for c in h)


def test_transaction_hash_deterministic():
    tx1 = _make_tx("TX-1")
    tx2 = _make_tx("TX-1")
    assert tx1.compute_hash() == tx2.compute_hash()


def test_transaction_hash_changes_with_amount():
    tx1 = _make_tx("TX-1", amount=1000.0)
    tx2 = _make_tx("TX-1", amount=2000.0)
    assert tx1.compute_hash() != tx2.compute_hash()


def test_transaction_hash_changes_with_prev():
    tx = _make_tx("TX-1")
    h_a = tx.compute_hash("0" * 64)
    h_b = tx.compute_hash("f" * 64)
    assert h_a != h_b


def test_transaction_payload_matches_generator():
    """Transaction.compute_hash must use the same payload as the generator."""
    tx = _make_tx("TX-1")
    prev = GENESIS_HASH
    expected = chain_hash(
        prev,
        _tx_payload(
            {
                "transaction_id": tx.transaction_id,
                "university_id": tx.university_id,
                "student_id": tx.student_id,
                "transaction_type": tx.transaction_type,
                "transaction_amount": tx.transaction_amount,
                "block_number": tx.block_number,
                "smart_contract_id": tx.smart_contract_id,
                "transaction_fee": tx.transaction_fee,
                "transaction_status": tx.transaction_status,
                "transaction_timestamp": pd.Timestamp(tx.transaction_timestamp),
            }
        ),
    )
    assert tx.compute_hash(prev) == expected


# ---------------------------------------------------------------------------
# Block-level Merkle and header
# ---------------------------------------------------------------------------

def test_merkle_root_empty_block_is_stable():
    b = Block(index=0, previous_hash=GENESIS_HASH)
    assert b.merkle_root() == b.merkle_root()
    assert len(b.merkle_root()) == 64


def test_merkle_root_changes_with_transactions():
    txs = _chain_three_txs()
    b_a = Block(index=0, previous_hash=GENESIS_HASH, transactions=[txs[0]])
    b_b = Block(index=0, previous_hash=GENESIS_HASH, transactions=txs)
    assert b_a.merkle_root() != b_b.merkle_root()


def test_header_hash_deterministic():
    txs = _chain_three_txs()
    b1 = Block(index=0, previous_hash=GENESIS_HASH, transactions=txs).finalize()
    b2 = Block(index=0, previous_hash=GENESIS_HASH, transactions=txs).finalize()
    assert b1.header_hash == b2.header_hash


# ---------------------------------------------------------------------------
# Chain verification
# ---------------------------------------------------------------------------

def test_chain_verifies_clean():
    txs = _chain_three_txs()
    bc = Blockchain(txs)
    v = bc.verify()
    assert v.passed
    assert v.n_blocks == 1
    assert v.n_transactions == 3
    assert v.transaction_layer.expected_breaks == 0
    assert v.transaction_layer.unexpected_breaks == 0


def test_chain_detects_tampered_hash():
    txs = _chain_three_txs()
    txs[1].transaction_hash = "0" * 64  # tamper
    bc = Blockchain(txs)
    v = bc.verify()
    # Tampering on tx[1] should break linkage at tx[1] (its prev mismatch
    # after tampering propagates) and cause hash mismatch at tx[1] itself.
    assert not v.passed
    assert v.transaction_layer.unexpected_breaks >= 1


# ---------------------------------------------------------------------------
# Contract validation
# ---------------------------------------------------------------------------

def test_contract_for_known_types():
    assert contract_for("tuition_payment") is ContractType.TUITION
    assert contract_for("token_issuance") is ContractType.TOKEN_ISSUANCE


def test_contract_rejects_unknown():
    with pytest.raises(SmartContractError):
        contract_for("not_a_type")


def test_validate_transaction_type_accepts_correct_pair():
    validate_transaction_type("SC-TUITION", "tuition_payment")
    validate_transaction_type("SC-TOKEN-ISS", "token_issuance")
    validate_transaction_type("SC-TOKEN-RED", "token_redemption")


def test_validate_transaction_type_rejects_wrong_pair():
    with pytest.raises(SmartContractError):
        validate_transaction_type("SC-TUITION", "token_issuance")
    with pytest.raises(SmartContractError):
        validate_transaction_type("SC-TOKEN-ISS", "tuition_payment")


# ---------------------------------------------------------------------------
# End-to-end: generated CSVs (skipped if absent)
# ---------------------------------------------------------------------------

_LIGHTWEIGHT = resolve("data/synthetic/lightweight")


@pytest.mark.integration
@pytest.mark.skipif(
    not (_LIGHTWEIGHT / "blockchain_transactions.csv").is_file(),
    reason="lightweight blockchain_transactions.csv not generated",
)
def test_generated_ledger_validates():
    validator = LedgerValidator.from_csv(_LIGHTWEIGHT / "blockchain_transactions.csv")
    report = validator.validate()
    assert report.chain_passed
    assert report.chain_unexpected_breaks == 0
    assert len(report.issues) == 0


@pytest.mark.integration
@pytest.mark.skipif(
    not (_LIGHTWEIGHT / "blockchain_transactions.csv").is_file(),
    reason="lightweight blockchain_transactions.csv not generated",
)
def test_generated_ledger_integrity():
    bc = Blockchain.from_csv(_LIGHTWEIGHT / "blockchain_transactions.csv")
    from src.utils.io_utils import read_csv

    uni = read_csv(_LIGHTWEIGHT / "universities.csv")
    stu = read_csv(_LIGHTWEIGHT / "students.csv")
    checker = IntegrityChecker(
        bc,
        valid_university_ids=uni["university_id"].astype(str),
        valid_student_ids=stu["student_id"].astype(str),
    )
    report = checker.validate()
    assert report.duplicate_hashes_ok
    assert report.foreign_keys_ok
    assert report.wallet_ids_ok
    assert report.timestamps_ok