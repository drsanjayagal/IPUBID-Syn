"""Deterministic seed derivation.

Project-wide rule: randomness is obtained only through
:func:`numpy.random.default_rng` seeded by :func:`child_seed`. Calling
``np.random.seed``, ``random.seed``, or using module-level ``np.random.*``
functions is prohibited. This makes every random stream reproducible from
``(master_seed, component_name)`` alone, independent of call order.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Iterable

import numpy as np

__all__ = [
    "SeedFactory",
    "child_seed",
    "rng_for",
    "seeds_for_list",
]

# Upper bound used when reducing a 256-bit hash to a SeedSequence entropy word.
_UINT32_MAX = 2**32 - 1


def _name_word(name: str) -> int:
    """Map ``name`` to a stable unsigned 32-bit integer.

    Uses the first 4 bytes of SHA-256. Collision probability is irrelevant at
    the scale of component names in this project (tens of names).
    """
    if not isinstance(name, str) or not name:
        raise ValueError("Seed component name must be a non-empty string.")
    digest = hashlib.sha256(name.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") & _UINT32_MAX


def child_seed(master_seed: int, name: str) -> int:
    """Return a deterministic 32-bit child seed from ``(master_seed, name)``.

    The derivation is stable across process restarts, machines, and call
    order. Two calls with the same arguments always return the same integer.
    """
    if not isinstance(master_seed, int) or master_seed < 0:
        raise ValueError(f"master_seed must be a non-negative int, got {master_seed!r}")

    sequence = np.random.SeedSequence([master_seed, _name_word(name)])
    state = sequence.generate_state(1, dtype=np.uint32)
    return int(state[0])


def rng_for(master_seed: int, name: str) -> np.random.Generator:
    """Return a fresh ``numpy.random.Generator`` for ``(master_seed, name)``."""
    return np.random.default_rng(child_seed(master_seed, name))


def seeds_for_list(master_seed: int, names: Iterable[str]) -> dict[str, int]:
    """Return ``{name: child_seed(master_seed, name)}`` for each name."""
    return {name: child_seed(master_seed, name) for name in names}


@dataclass(frozen=True)
class SeedFactory:
    """Convenience wrapper bundling a master seed and stable name prefixes."""

    master_seed: int
    namespace: str = ""

    def _qualify(self, name: str) -> str:
        if not name:
            raise ValueError("Seed name must be non-empty.")
        return f"{self.namespace}.{name}" if self.namespace else name

    def seed(self, name: str) -> int:
        return child_seed(self.master_seed, self._qualify(name))

    def rng(self, name: str) -> np.random.Generator:
        return np.random.default_rng(self.seed(name))

    def with_namespace(self, namespace: str) -> "SeedFactory":
        prefix = f"{self.namespace}.{namespace}" if self.namespace else namespace
        return SeedFactory(master_seed=self.master_seed, namespace=prefix)