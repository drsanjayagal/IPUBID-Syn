"""SHA-256 helpers and canonical hashing.

Two distinct hash concepts are provided:

- **JSON hashing** (:func:`hash_json`): used for configuration hashes and
  dataset metadata. Key order is normalized via canonical JSON.
- **Chain hashing** (:func:`chain_hash`): used by the blockchain simulation.
  It is defined as ``SHA-256(previous_hash || payload)`` rendered as lowercase
  hexadecimal. The concatenation is byte-level, with both inputs UTF-8 encoded.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

__all__ = [
    "sha256_hex_str",
    "sha256_hex_bytes",
    "sha256_file",
    "canonical_json",
    "hash_json",
    "chain_hash",
]

_READ_CHUNK = 1 << 20  # 1 MiB


def sha256_hex_bytes(data: bytes) -> str:
    """Return the SHA-256 digest of ``data`` as lowercase hex."""
    return hashlib.sha256(data).hexdigest()


def sha256_hex_str(text: str) -> str:
    """Return the SHA-256 digest of ``text`` (UTF-8) as lowercase hex."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: str | Path, *, chunk_size: int = _READ_CHUNK) -> str:
    """Stream the SHA-256 digest of a file without loading it into memory."""
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            block = fh.read(chunk_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def canonical_json(obj: Any) -> str:
    """Return the canonical JSON representation of ``obj``.

    Canonical form: keys sorted lexicographically, no whitespace between
    tokens, ASCII-escaped, and non-serializable values coerced to ``str``.
    """
    return json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        default=str,
    )


def hash_json(obj: Any) -> str:
    """Return ``sha256_hex_str(canonical_json(obj))``."""
    return sha256_hex_str(canonical_json(obj))


def chain_hash(previous_hash: str, payload: str) -> str:
    """Return the SHA-256 chain hash for ``payload`` linked to ``previous_hash``.

    Parameters
    ----------
    previous_hash:
        Hex digest of the previous block or transaction. The genesis value is
        the string ``"0" * 64``.
    payload:
        UTF-8 string representation of the entity being hashed.
    """
    if not isinstance(previous_hash, str):
        raise TypeError(f"previous_hash must be str, got {type(previous_hash).__name__}")
    if not isinstance(payload, str):
        raise TypeError(f"payload must be str, got {type(payload).__name__}")
    combined = (previous_hash + payload).encode("utf-8")
    return hashlib.sha256(combined).hexdigest()