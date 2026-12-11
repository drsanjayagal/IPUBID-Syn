"""Smart-contract type registry and per-contract transaction-type validation.

The generator assigns a ``smart_contract_id`` per transaction based on
``transaction_type``. This module makes that mapping explicit and adds a
``validate_transaction_type`` function used by the ledger validator and tests.
"""

from __future__ import annotations

from enum import Enum

__all__ = [
    "ContractType",
    "SmartContractError",
    "contract_for",
    "validate_transaction_type",
]


class SmartContractError(ValueError):
    """Raised when a transaction violates its contract's type constraints."""


class ContractType(str, Enum):
    TUITION = "SC-TUITION"
    TOKEN_ISSUANCE = "SC-TOKEN-ISS"
    TOKEN_REDEMPTION = "SC-TOKEN-RED"
    SCHOLARSHIP = "SC-SCHOLAR"
    REFUND = "SC-REFUND"
    LOYALTY = "SC-LOYALTY"
    GENERIC = "SC-GENERIC"


_TRANSACTION_TYPE_TO_CONTRACT: dict[str, ContractType] = {
    "tuition_payment": ContractType.TUITION,
    "token_issuance": ContractType.TOKEN_ISSUANCE,
    "token_redemption": ContractType.TOKEN_REDEMPTION,
    "scholarship_disbursement": ContractType.SCHOLARSHIP,
    "fee_refund": ContractType.REFUND,
    "loyalty_reward": ContractType.LOYALTY,
}

# Allowed transaction types per contract (reverse view).
_ALLOWED_TYPES: dict[ContractType, frozenset[str]] = {
    ContractType.TUITION: frozenset({"tuition_payment"}),
    ContractType.TOKEN_ISSUANCE: frozenset({"token_issuance"}),
    ContractType.TOKEN_REDEMPTION: frozenset({"token_redemption"}),
    ContractType.SCHOLARSHIP: frozenset({"scholarship_disbursement"}),
    ContractType.REFUND: frozenset({"fee_refund"}),
    ContractType.LOYALTY: frozenset({"loyalty_reward"}),
    ContractType.GENERIC: frozenset(
        {
            "tuition_payment",
            "token_issuance",
            "token_redemption",
            "scholarship_disbursement",
            "fee_refund",
            "loyalty_reward",
        }
    ),
}


def contract_for(transaction_type: str) -> ContractType:
    """Return the canonical contract for ``transaction_type``."""
    if transaction_type not in _TRANSACTION_TYPE_TO_CONTRACT:
        raise SmartContractError(
            f"Unknown transaction_type '{transaction_type}'. "
            f"Known: {sorted(_TRANSACTION_TYPE_TO_CONTRACT)}."
        )
    return _TRANSACTION_TYPE_TO_CONTRACT[transaction_type]


def validate_transaction_type(
    contract_id: str, transaction_type: str
) -> None:
    """Raise :class:`SmartContractError` if the pair is not permitted."""
    try:
        ctype = ContractType(contract_id)
    except ValueError as exc:
        raise SmartContractError(
            f"Unknown contract id '{contract_id}'."
        ) from exc
    if transaction_type not in _ALLOWED_TYPES[ctype]:
        raise SmartContractError(
            f"Contract {ctype.value} does not accept transaction_type "
            f"'{transaction_type}'."
        )