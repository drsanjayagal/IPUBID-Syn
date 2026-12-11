"""Structured logging with per-execution run identifiers.

Design rules:

- No module calls ``logging.basicConfig`` at import time. The root logger is
  configured once per process via :func:`configure_root_logger`.
- Each call to :func:`configure_root_logger` with ``reset=True`` clears existing
  root handlers, so repeated configuration inside notebooks does not duplicate
  log lines.
- Log files are written with UTF-8 encoding on all platforms, including Windows.
"""

from __future__ import annotations

import logging
import sys
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

from .paths import ensure_dir, resolve

__all__ = [
    "RunContext",
    "configure_root_logger",
    "get_logger",
    "new_run_id",
]

_DEFAULT_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_DEFAULT_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
_DEFAULT_LOG_DIR = "results/logs"


def new_run_id(prefix: str = "run") -> str:
    """Return a sortable, unique run identifier."""
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    short = uuid.uuid4().hex[:6]
    return f"{prefix}_{timestamp}_{short}"


def configure_root_logger(
    *,
    run_id: str | None = None,
    level: int | str = logging.INFO,
    log_dir: str | Path | None = None,
    log_filename: str | None = None,
    to_console: bool = True,
    to_file: bool = True,
    fmt: str = _DEFAULT_FORMAT,
    datefmt: str = _DEFAULT_DATE_FORMAT,
    max_bytes: int = 10 * 1024 * 1024,
    backup_count: int = 5,
    reset: bool = True,
) -> Path | None:
    """Configure the root logger and return the log file path, if any.

    Parameters
    ----------
    run_id:
        If given, the default log file name becomes ``<run_id>.log``.
    log_dir:
        Directory for log files. Relative paths are resolved against the
        repository root.
    log_filename:
        Overrides the file name derived from ``run_id``.
    to_console, to_file:
        Toggle the two handlers independently.
    reset:
        When ``True`` (the default), remove existing handlers from the root
        logger before adding new ones.

    Returns
    -------
    Path | None
        Absolute path to the log file, or ``None`` if ``to_file`` is ``False``.
    """
    if isinstance(level, str):
        level = logging.getLevelName(level.upper())

    root = logging.getLogger()
    if reset:
        for handler in list(root.handlers):
            root.removeHandler(handler)
            handler.close()

    root.setLevel(level)
    formatter = logging.Formatter(fmt=fmt, datefmt=datefmt)

    if to_console:
        console = logging.StreamHandler(stream=sys.stdout)
        console.setFormatter(formatter)
        console.setLevel(level)
        root.addHandler(console)

    log_path: Path | None = None
    if to_file:
        target_dir = Path(log_dir) if log_dir is not None else Path(_DEFAULT_LOG_DIR)
        if not target_dir.is_absolute():
            target_dir = resolve(target_dir)
        ensure_dir(target_dir)

        if log_filename is None:
            log_filename = f"{run_id or new_run_id('log')}.log"
        log_path = (target_dir / log_filename).resolve()

        file_handler = RotatingFileHandler(
            log_path,
            maxBytes=max_bytes,
            backupCount=backup_count,
            encoding="utf-8",
        )
        file_handler.setFormatter(formatter)
        file_handler.setLevel(level)
        root.addHandler(file_handler)

    return log_path


def get_logger(name: str) -> logging.Logger:
    """Return a named child of the root logger.

    Ensures the root logger has at least a console handler so that early
    library-style imports do not raise ``No handlers could be found``.
    """
    root = logging.getLogger()
    if not root.handlers:
        configure_root_logger(reset=False)
    return logging.getLogger(name)


@dataclass(frozen=True)
class RunContext:
    """Bundle of execution-scoped logging metadata.

    A single :class:`RunContext` should be created at the top of every entry
    point (script or experiment) and passed down to modules that need the
    run ID for stamping output metadata.
    """

    run_id: str
    log_path: Path | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def start(
        cls,
        *,
        prefix: str = "run",
        level: int | str = logging.INFO,
        log_dir: str | Path | None = None,
        to_console: bool = True,
        to_file: bool = True,
        extra: dict[str, Any] | None = None,
    ) -> "RunContext":
        """Create a new :class:`RunContext` and configure the root logger."""
        run_id = new_run_id(prefix)
        log_path = configure_root_logger(
            run_id=run_id,
            level=level,
            log_dir=log_dir,
            to_console=to_console,
            to_file=to_file,
        )
        return cls(run_id=run_id, log_path=log_path, extra=dict(extra or {}))

    def logger(self, name: str) -> logging.Logger:
        """Return a child logger pre-tagged with this run's identifier."""
        log = logging.getLogger(f"{name}[{self.run_id}]")
        log.setLevel(logging.getLogger().level)
        return log