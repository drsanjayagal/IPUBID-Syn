"""Synthetic data generation for IPUBID-Syn.

This package contains:

- :mod:`src.data_generation.schema` — the column contract shared by every
  generator, validator, and feature builder.
- One generator module per dataset (``university_generator``, ``student_generator``,
  ...), each exposing a ``generate(cfg, rng, out_dir) -> GenerationResult``
  function.
- :mod:`src.data_generation.dataset_orchestrator` — the ordered pipeline that
  invokes each generator with the correct seed and shared context.

Public re-exports are added incrementally as each generator module is
implemented, so this ``__init__`` stays importable at every Phase 3 milestone.
"""

from __future__ import annotations

from .schema import (
    BLOCKCHAIN_TRANSACTIONS,
    DATASETS,
    DEFI_TRANSACTIONS,
    INSTITUTIONAL_DECISIONS,
    MARKETING_CAMPAIGNS,
    STUDENTS,
    TOKEN_TRANSACTIONS,
    UNIVERSITIES,
    ColumnSpec,
    DatasetSpec,
    DatasetValidationError,
    ExperimentSchemaError,
    Role,
    get_spec,
    iter_specs,
)

__all__ = [
    # specs
    "ColumnSpec",
    "DatasetSpec",
    "Role",
    "UNIVERSITIES",
    "STUDENTS",
    "MARKETING_CAMPAIGNS",
    "BLOCKCHAIN_TRANSACTIONS",
    "TOKEN_TRANSACTIONS",
    "DEFI_TRANSACTIONS",
    "INSTITUTIONAL_DECISIONS",
    "DATASETS",
    "get_spec",
    "iter_specs",
    # errors
    "DatasetValidationError",
    "ExperimentSchemaError",
]