"""Cross-cutting integrity checks beyond chain verification.

Checks performed:

- ``checksum_match``: SHA-256 of the CSV matches a recorded value.
- ``no_duplicate_hashes``: every non-duplicate-hash anomaly has a unique
  transaction_hash. Duplicate-hash anomalies are expected and permitted.
- ``foreign_keys_resolve``: every ``university_id`` / ``student_id`` exists
  in the referenced datasets when those datasets are provided.
- ``wallet_id_consistent``: wallet_id matches
  ``"W-INST-<tail>"`` for institutional transactions and
  ``"W-" + sha256(f"{university_id}|{student_id}")[:12]`` for student ones.
- ``timestamp_monotonic_within_block``: within a block, transactions are
  ordered by timestamp (non-strict).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import pandas as pd

from ..utils.hashing import sha256_file, sha256_hex_str
from ..utils.io_utils import read_csv
from .blockchain import Blockchain

__all__ = ["IntegrityChecker", "IntegrityReport"]


@dataclass
class IntegrityReport:
    checksum_match: bool | None
    duplicate_hashes_ok: bool
    foreign_keys_ok: bool
    wallet_ids_ok: bool
    timestamps_ok: bool
    n_duplicate_hashes_expected: int = 0
    n_duplicate_hashes_observed: int = 0
    issues: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return (
            (self.checksum_match is not False)
            and self.duplicate_hashes_ok
            and self.foreign_keys_ok
            and self.wallet_ids_ok
            and self.timestamps_ok
        )

    def as_dict(self) -> dict:
        return {
            "passed": self.passed,
            "checksum_match": self.checksum_match,
            "duplicate_hashes_ok": self.duplicate_hashes_ok,
            "foreign_keys_ok": self.foreign_keys_ok,
            "wallet_ids_ok": self.wallet_ids_ok,
            "timestamps_ok": self.timestamps_ok,
            "n_duplicate_hashes_expected": self.n_duplicate_hashes_expected,
            "n_duplicate_hashes_observed": self.n_duplicate_hashes_observed,
            "n_issues": len(self.issues),
            "issues": list(self.issues),
        }


def _expected_wallet(university_id: str, student_id: str | None) -> str:
    if student_id is None:
        tail = university_id.split("-")[-1]
        return f"W-INST-{tail}"
    return "W-" + sha256_hex_str(f"{university_id}|{student_id}")[:12]


class IntegrityChecker:
    """Run every integrity check and return a structured report."""

    def __init__(
        self,
        blockchain: Blockchain,
        csv_path: str | Path | None = None,
        recorded_checksum: str | None = None,
        valid_university_ids: Iterable[str] | None = None,
        valid_student_ids: Iterable[str] | None = None,
    ) -> None:
        self._blockchain = blockchain
        self._csv_path = Path(csv_path) if csv_path is not None else None
        self._recorded_checksum = recorded_checksum
        self._valid_universities = (
            set(str(x) for x in valid_university_ids)
            if valid_university_ids is not None else None
        )
        self._valid_students = (
            set(str(x) for x in valid_student_ids)
            if valid_student_ids is not None else None
        )

    def _check_checksum(self) -> tuple[bool | None, list[str]]:
        if self._csv_path is None or self._recorded_checksum is None:
            return None, []
        if not self._csv_path.is_file():
            return False, [f"CSV not found: {self._csv_path}"]
        actual = sha256_file(self._csv_path)
        if actual != self._recorded_checksum:
            return False, [
                f"checksum mismatch: recorded={self._recorded_checksum[:16]} "
                f"actual={actual[:16]}"
            ]
        return True, []

    def _check_duplicates(self) -> tuple[bool, int, int, list[str]]:
        hashes = [t.transaction_hash for t in self._blockchain.transactions]
        total = len(hashes)
        unique = len(set(hashes))
        observed_duplicates = total - unique

        declared_dups = sum(
            1 for t in self._blockchain.transactions
            if t.anomaly_type == "duplicate_hash"
        )
        issues: list[str] = []
        ok = True
        # Observed duplicates must not exceed declared duplicates; if they do,
        # there are accidental collisions in the normal stream.
        if observed_duplicates > declared_dups:
            ok = False
            issues.append(
                f"observed duplicates ({observed_duplicates}) exceed declared "
                f"duplicate_hash anomalies ({declared_dups})"
            )
        return ok, declared_dups, observed_duplicates, issues

    def _check_fks(self) -> tuple[bool, list[str]]:
        issues: list[str] = []
        if self._valid_universities is not None:
            for tx in self._blockchain.transactions:
                if tx.university_id not in self._valid_universities:
                    issues.append(
                        f"{tx.transaction_id}: unknown university_id "
                        f"'{tx.university_id}'"
                    )
                    if len(issues) > 20:
                        break
        if self._valid_students is not None:
            for tx in self._blockchain.transactions:
                if tx.student_id is not None and tx.student_id not in self._valid_students:
                    issues.append(
                        f"{tx.transaction_id}: unknown student_id "
                        f"'{tx.student_id}'"
                    )
                    if len(issues) > 20:
                        break
        return len(issues) == 0, issues

    def _check_wallets(self) -> tuple[bool, list[str]]:
        issues: list[str] = []
        for tx in self._blockchain.transactions:
            expected = _expected_wallet(tx.university_id, tx.student_id)
            if tx.wallet_id != expected:
                issues.append(
                    f"{tx.transaction_id}: wallet_id='{tx.wallet_id}' "
                    f"expected='{expected}'"
                )
                if len(issues) > 20:
                    break
        return len(issues) == 0, issues

    def _check_timestamps(self) -> tuple[bool, list[str]]:
        issues: list[str] = []
        for idx, block in self._blockchain.blocks.items():
            timestamps = [t.transaction_timestamp for t in block.transactions]
            if timestamps != sorted(timestamps):
                issues.append(f"block {idx}: timestamps not monotonic")
        return len(issues) == 0, issues

    def validate(self) -> IntegrityReport:
        checksum_ok, checksum_issues = self._check_checksum()
        dup_ok, declared_dups, observed_dups, dup_issues = self._check_duplicates()
        fk_ok, fk_issues = self._check_fks()
        wallet_ok, wallet_issues = self._check_wallets()
        ts_ok, ts_issues = self._check_timestamps()

        return IntegrityReport(
            checksum_match=checksum_ok,
            duplicate_hashes_ok=dup_ok,
            foreign_keys_ok=fk_ok,
            wallet_ids_ok=wallet_ok,
            timestamps_ok=ts_ok,
            n_duplicate_hashes_expected=declared_dups,
            n_duplicate_hashes_observed=observed_dups,
            issues=checksum_issues + dup_issues + fk_issues + wallet_issues + ts_issues,
        )