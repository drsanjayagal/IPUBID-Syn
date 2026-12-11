"""Utility layer for IPUBID-Syn.

This is the bottom of the dependency graph (layer L1). It provides:

- :mod:`src.utils.paths` — repository root discovery and path resolution
- :mod:`src.utils.logging_utils` — structured logging with run identifiers
- :mod:`src.utils.config_loader` — YAML loading, validation, and config hashing
- :mod:`src.utils.seed_utils` — deterministic ``SeedSequence``-based child seeds
- :mod:`src.utils.io_utils` — chunked reads, atomic writes, dtype maps
- :mod:`src.utils.hashing` — SHA-256 and canonical JSON hashing

Nothing in this package imports from a higher layer. Nothing in this package
calls global seeding functions (``np.random.seed``, ``random.seed``).
"""

from __future__ import annotations

from .config_loader import (
    ConfigError,
    config_hash,
    deep_merge,
    load_all_configs,
    load_config,
    resolve_paths_block,
    validate_dataset_config,
    validate_experiment_config,
    validate_model_config,
    validate_visualization_config,
)
from .hashing import (
    canonical_json,
    chain_hash,
    hash_json,
    sha256_hex_bytes,
    sha256_hex_str,
    sha256_file,
)
from .io_utils import (
    iter_csv_chunks,
    read_csv,
    read_json,
    write_csv_atomic,
    write_json_atomic,
)
from .logging_utils import (
    RunContext,
    configure_root_logger,
    get_logger,
    new_run_id,
)
from .paths import (
    PROJECT_ROOT,
    ensure_dir,
    find_repo_root,
    resolve,
)
from .seed_utils import (
    SeedFactory,
    child_seed,
    rng_for,
    seeds_for_list,
)

__all__ = [
    # paths
    "PROJECT_ROOT",
    "find_repo_root",
    "resolve",
    "ensure_dir",
    # logging
    "RunContext",
    "configure_root_logger",
    "get_logger",
    "new_run_id",
    # config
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
    # seeds
    "SeedFactory",
    "child_seed",
    "rng_for",
    "seeds_for_list",
    # io
    "read_csv",
    "iter_csv_chunks",
    "write_csv_atomic",
    "write_json_atomic",
    "read_json",
    # hashing
    "sha256_hex_str",
    "sha256_hex_bytes",
    "sha256_file",
    "canonical_json",
    "hash_json",
    "chain_hash",
]