"""Atomic writes and chunked reads.

Windows-compatible: all files are opened with UTF-8 encoding. Atomic writes
use a unique temporary file in the destination directory followed by
``os.replace``, which is atomic on NTFS for same-volume renames.
"""

from __future__ import annotations

import json
import os
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pandas as pd

from .paths import PROJECT_ROOT, ensure_dir

__all__ = [
    "read_csv",
    "iter_csv_chunks",
    "write_csv_atomic",
    "write_json_atomic",
    "read_json",
]

_DEFAULT_CHUNK = 50_000
_CSV_ENCODING = "utf-8"


def _abs(path: str | os.PathLike[str]) -> Path:
    p = Path(path)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def read_csv(
    path: str | os.PathLike[str],
    *,
    dtype: dict[str, Any] | None = None,
    usecols: list[str] | None = None,
    parse_dates: list[str] | None = None,
    nrows: int | None = None,
) -> pd.DataFrame:
    """Read a CSV with UTF-8 encoding and optional dtype enforcement."""
    target = _abs(path)
    if not target.is_file():
        raise FileNotFoundError(f"CSV not found: {target}")
    return pd.read_csv(
        target,
        dtype=dtype,
        usecols=usecols,
        parse_dates=parse_dates,
        nrows=nrows,
        encoding=_CSV_ENCODING,
    )


def iter_csv_chunks(
    path: str | os.PathLike[str],
    *,
    chunk_size: int = _DEFAULT_CHUNK,
    dtype: dict[str, Any] | None = None,
    usecols: list[str] | None = None,
) -> Iterator[pd.DataFrame]:
    """Yield successive DataFrame chunks of a CSV file."""
    target = _abs(path)
    if not target.is_file():
        raise FileNotFoundError(f"CSV not found: {target}")
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    return pd.read_csv(
        target,
        chunksize=chunk_size,
        dtype=dtype,
        usecols=usecols,
        encoding=_CSV_ENCODING,
    )


def _unique_tmp(target: Path) -> Path:
    suffix = f".{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
    return target.with_name(target.name + suffix)


def write_csv_atomic(
    df: pd.DataFrame,
    path: str | os.PathLike[str],
    *,
    index: bool = False,
    float_format: str | None = None,
) -> Path:
    """Write ``df`` to ``path`` atomically and return the resolved path."""
    target = _abs(path)
    ensure_dir(target.parent)
    tmp = _unique_tmp(target)
    try:
        df.to_csv(
            tmp,
            index=index,
            float_format=float_format,
            encoding=_CSV_ENCODING,
        )
        os.replace(tmp, target)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
    return target


def write_json_atomic(obj: Any, path: str | os.PathLike[str]) -> Path:
    """Serialize ``obj`` to JSON atomically and return the resolved path."""
    target = _abs(path)
    ensure_dir(target.parent)
    tmp = _unique_tmp(target)
    try:
        with tmp.open("w", encoding=_CSV_ENCODING, newline="\n") as fh:
            json.dump(obj, fh, indent=2, sort_keys=True, ensure_ascii=True, default=str)
            fh.write("\n")
        os.replace(tmp, target)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
    return target


def read_json(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Read a JSON object from ``path``."""
    target = _abs(path)
    if not target.is_file():
        raise FileNotFoundError(f"JSON not found: {target}")
    with target.open("r", encoding=_CSV_ENCODING) as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"JSON root must be a mapping in {target}")
    return data