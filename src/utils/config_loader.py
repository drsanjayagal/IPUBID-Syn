"""YAML configuration loading, validation, merging, and hashing.

This module centralizes every read of a YAML file in the project. Two rules
apply project-wide:

1. No module reads a YAML file directly with ``yaml.safe_load``.
2. Every loaded configuration that influences a result artifact is hashed
   via :func:`config_hash` and stamped into that artifact's metadata.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

from .hashing import hash_json
from .paths import PROJECT_ROOT, resolve

__all__ = [
    "ConfigError",
    "load_config",
    "load_all_configs",
    "deep_merge",
    "config_hash",
    "resolve_paths_block",
    "validate_dataset_config",
    "validate_model_config",
    "validate_experiment_config",
    "validate_visualization_config",
]

_CONFIG_FILES: dict[str, str] = {
    "global": "config/config.yaml",
    "dataset": "config/dataset_config.yaml",
    "model": "config/model_config.yaml",
    "experiment": "config/experiment_config.yaml",
    "visualization": "config/visualization_config.yaml",
}


class ConfigError(ValueError):
    """Raised when a configuration file is missing or malformed."""


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML file and return its parsed contents as a dict.

    Raises
    ------
    ConfigError
        If the file does not exist, is empty, or does not parse to a mapping.
    """
    resolved = Path(path)
    if not resolved.is_absolute():
        resolved = resolve(resolved)

    if not resolved.is_file():
        raise ConfigError(f"Configuration file not found: {resolved}")

    with resolved.open("r", encoding="utf-8") as fh:
        try:
            parsed = yaml.safe_load(fh)
        except yaml.YAMLError as exc:
            raise ConfigError(f"Failed to parse YAML at {resolved}: {exc}") from exc

    if parsed is None:
        raise ConfigError(f"Configuration file is empty: {resolved}")
    if not isinstance(parsed, dict):
        raise ConfigError(
            f"Configuration root must be a mapping, got {type(parsed).__name__}: {resolved}"
        )
    return parsed


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Return a new dict with ``override`` merged over ``base`` recursively.

    Neither input is mutated. Nested mappings are merged; all other types in
    ``override`` replace the corresponding value in ``base``.
    """
    result: dict[str, Any] = copy.deepcopy(base)
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def load_all_configs(
    config_dir: str | Path | None = None,
    *,
    overrides: dict[str, dict[str, Any]] | None = None,
) -> dict[str, dict[str, Any]]:
    """Load all five YAML configurations and return them keyed by short name.

    Parameters
    ----------
    config_dir:
        Overrides the default ``config/`` location. File names within the
        directory remain the canonical names declared in ``_CONFIG_FILES``.
    overrides:
        Optional per-config override blocks applied on top of the loaded file
        via :func:`deep_merge`. Keys match the short names in the returned dict
        (``"global"``, ``"dataset"``, ...).

    Returns
    -------
    dict
        ``{"global": {...}, "dataset": {...}, "model": {...},
           "experiment": {...}, "visualization": {...}}``
    """
    base_dir = Path(config_dir) if config_dir is not None else None
    result: dict[str, dict[str, Any]] = {}
    for short_name, relative in _CONFIG_FILES.items():
        path = (
            Path(relative)
            if base_dir is None
            else base_dir / Path(relative).name
        )
        cfg = load_config(path)
        if overrides and short_name in overrides:
            cfg = deep_merge(cfg, overrides[short_name])
        result[short_name] = cfg
    return result


def config_hash(config: dict[str, Any]) -> str:
    """Return a stable SHA-256 hash of ``config`` via canonical JSON.

    Two configurations that are equal in structure but differ in key order
    produce the same hash. Values must be JSON-serializable; non-serializable
    objects are coerced to ``str`` by :func:`hashing.canonical_json`.
    """
    return hash_json(config)


def resolve_paths_block(config: dict[str, Any]) -> dict[str, Path]:
    """Resolve the ``paths:`` block of ``config.yaml`` to absolute Paths.

    Returns an empty dict if no ``paths`` block is present. Values are resolved
    relative to :data:`paths.PROJECT_ROOT`. No directory creation is performed.
    """
    paths_block = config.get("paths") or {}
    if not isinstance(paths_block, dict):
        raise ConfigError("Expected 'paths' to be a mapping.")
    resolved: dict[str, Path] = {}
    for key, value in paths_block.items():
        if not isinstance(value, str):
            raise ConfigError(f"paths.{key} must be a string, got {type(value).__name__}")
        resolved[key] = resolve(value)
    return resolved


# ---------------------------------------------------------------------------
# Validators
# ---------------------------------------------------------------------------

def _require(cfg: dict[str, Any], key: str, context: str) -> Any:
    if key not in cfg:
        raise ConfigError(f"{context}: missing required key '{key}'.")
    return cfg[key]


def validate_dataset_config(cfg: dict[str, Any]) -> None:
    """Validate structural requirements of ``dataset_config.yaml``."""
    if cfg.get("schema_version") != 1:
        raise ConfigError("dataset_config: schema_version must be 1.")

    profiles = _require(cfg, "profiles", "dataset_config")
    if not isinstance(profiles, dict):
        raise ConfigError("dataset_config: 'profiles' must be a mapping.")
    required_profiles = {"lightweight", "standard", "extended"}
    missing = required_profiles - set(profiles)
    if missing:
        raise ConfigError(f"dataset_config: missing profiles {sorted(missing)}.")

    required_keys = {
        "universities",
        "students",
        "marketing_rows",
        "blockchain_transactions",
        "token_transactions",
        "defi_transactions",
    }
    for name, body in profiles.items():
        if not isinstance(body, dict):
            raise ConfigError(f"dataset_config.profiles.{name} must be a mapping.")
        absent = required_keys - set(body)
        if absent:
            raise ConfigError(
                f"dataset_config.profiles.{name}: missing keys {sorted(absent)}."
            )
        for k in required_keys:
            if not isinstance(body[k], int) or body[k] <= 0:
                raise ConfigError(
                    f"dataset_config.profiles.{name}.{k} must be a positive int."
                )

    _require(cfg, "temporal", "dataset_config")
    _require(cfg, "missingness", "dataset_config")
    _require(cfg, "noise", "dataset_config")
    _require(cfg, "class_imbalance", "dataset_config")
    _require(cfg, "anomalies", "dataset_config")
    _require(cfg, "referential_integrity", "dataset_config")
    _require(cfg, "blockchain", "dataset_config")


def validate_model_config(cfg: dict[str, Any]) -> None:
    """Validate structural requirements of ``model_config.yaml``."""
    if cfg.get("schema_version") != 1:
        raise ConfigError("model_config: schema_version must be 1.")
    for section in ("classification", "regression", "anomaly", "clustering"):
        block = _require(cfg, section, "model_config")
        if not isinstance(block, dict) or not block:
            raise ConfigError(f"model_config.{section} must be a non-empty mapping.")
        for name, body in block.items():
            if not isinstance(body, dict):
                raise ConfigError(f"model_config.{section}.{name} must be a mapping.")
            if "enabled" not in body:
                raise ConfigError(
                    f"model_config.{section}.{name} missing 'enabled' flag."
                )
    cv = _require(cfg, "cross_validation", "model_config")
    for key in ("primary", "secondary", "generalization"):
        if key not in cv:
            raise ConfigError(f"model_config.cross_validation missing '{key}'.")


def validate_experiment_config(cfg: dict[str, Any]) -> None:
    """Validate structural requirements of ``experiment_config.yaml``."""
    if cfg.get("schema_version") != 1:
        raise ConfigError("experiment_config: schema_version must be 1.")
    expected = {
        f"experiment_{i:02d}_{name}"
        for i, name in [
            (1, "engagement"),
            (2, "marketing"),
            (3, "blockchain"),
            (4, "tokenomics"),
            (5, "defi"),
            (6, "explainability"),
            (7, "integrated_dss"),
            (8, "robustness"),
            (9, "ablation"),
        ]
    }
    missing = expected - set(cfg)
    if missing:
        raise ConfigError(f"experiment_config: missing experiments {sorted(missing)}.")
    _require(cfg, "global", "experiment_config")


def validate_visualization_config(cfg: dict[str, Any]) -> None:
    """Validate structural requirements of ``visualization_config.yaml``."""
    if cfg.get("schema_version") != 1:
        raise ConfigError("visualization_config: schema_version must be 1.")
    glob = _require(cfg, "global", "visualization_config")
    if glob.get("dpi") != 600:
        raise ConfigError("visualization_config.global.dpi must be 600.")
    if not isinstance(glob.get("export_formats"), list):
        raise ConfigError("visualization_config.global.export_formats must be a list.")
    if "figures" not in cfg or not isinstance(cfg["figures"], dict):
        raise ConfigError("visualization_config.figure must be a non-empty mapping.")