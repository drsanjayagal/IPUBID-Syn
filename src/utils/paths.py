"""Repository path discovery and resolution.

The repository root is defined by the presence of ``pyproject.toml`` **and** a
``src/`` directory in the same ancestor. This makes the module robust to being
executed from any working directory, including ``scripts/`` via
``python scripts/x.py`` on Windows, where ``sys.path[0]`` is ``scripts/`` rather
than the repository root.
"""

from __future__ import annotations

import os
from pathlib import Path

__all__ = [
    "PROJECT_ROOT",
    "find_repo_root",
    "resolve",
    "ensure_dir",
]

_ROOT_MARKERS: tuple[str, ...] = ("pyproject.toml",)


def find_repo_root(start: Path | str | None = None) -> Path:
    """Return the repository root by walking up from ``start``.

    Parameters
    ----------
    start:
        File or directory to start from. Defaults to this module's location.

    Raises
    ------
    RuntimeError
        If no ancestor directory contains ``pyproject.toml`` and ``src/``.
    """
    if start is None:
        start_path = Path(__file__).resolve()
    else:
        start_path = Path(start).resolve()

    current = start_path if start_path.is_dir() else start_path.parent
    for candidate in (current, *current.parents):
        if all((candidate / marker).is_file() for marker in _ROOT_MARKERS) and (
            candidate / "src"
        ).is_dir():
            return candidate

    raise RuntimeError(
        f"Could not locate repository root from {start_path}. "
        f"Expected an ancestor containing {_ROOT_MARKERS} and 'src/'."
    )


PROJECT_ROOT: Path = find_repo_root()


def resolve(relative: str | os.PathLike[str]) -> Path:
    """Resolve ``relative`` against :data:`PROJECT_ROOT`.

    Absolute inputs are returned unchanged. No existence check is performed;
    callers that need a directory to exist should call :func:`ensure_dir`.
    """
    path = Path(relative)
    if path.is_absolute():
        return path
    return (PROJECT_ROOT / path).resolve()


def ensure_dir(path: str | os.PathLike[str]) -> Path:
    """Create ``path`` (and parents) if missing and return it resolved.

    A no-op if ``path`` already exists as a directory.
    """
    directory = Path(path)
    if not directory.is_absolute():
        directory = PROJECT_ROOT / directory
    directory.mkdir(parents=True, exist_ok=True)
    return directory.resolve()