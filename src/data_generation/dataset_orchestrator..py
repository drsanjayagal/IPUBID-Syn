"""Ordered dataset generation with per-dataset resume support.

Ordering constraint
-------------------
Generators run in this exact order:

    universities -> students -> marketing_campaigns -> blockchain_transactions
    -> token_transactions -> defi_transactions -> institutional_decisions

Each generator receives ``upstream`` containing paths to every dataset already
produced. Referential integrity is guaranteed by construction because each
generator only reads from datasets earlier in the chain.

Resume semantics
----------------
For each dataset, a *fingerprint* is derived from:

- dataset name
- profile name
- row-count target for that dataset in that profile
- master seed
- config hash (SHA-256 of the dataset config)

The generator's metadata JSON records this fingerprint. On resume, if:

1. the metadata JSON exists and parses,
2. the recorded fingerprint matches the current fingerprint, and
3. the CSV exists and its SHA-256 matches ``checksum_sha256`` in the metadata,

then that generator is skipped, and the previous result descriptor is reused
from the metadata. Otherwise the dataset is (re)generated.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from ..utils.config_loader import config_hash
from ..utils.hashing import sha256_file
from ..utils.io_utils import read_json, write_json_atomic
from ..utils.paths import ensure_dir
from ..utils.seed_utils import child_seed
from .blockchain_generator import generate as gen_blockchain
from .decision_generator import generate as gen_decisions
from .defi_generator import generate as gen_defi
from .marketing_generator import generate as gen_marketing
from .schema import (
    BLOCKCHAIN_TRANSACTIONS,
    DEFI_TRANSACTIONS,
    INSTITUTIONAL_DECISIONS,
    MARKETING_CAMPAIGNS,
    STUDENTS,
    TOKEN_TRANSACTIONS,
    UNIVERSITIES,
)
from .student_generator import generate as gen_students
from .token_generator import generate as gen_token
from .university_generator import generate as gen_universities

__all__ = ["OrchestrationResult", "orchestrate"]

_MANIFEST_FILENAME = "dataset_manifest.json"


@dataclass(frozen=True)
class _Step:
    """One generation step in the ordered pipeline."""

    dataset: str
    row_key: str  # key into profiles[profile] providing the target row count
    meta_filename: str
    generator: Callable[..., dict]
    row_arg: str  # kwarg name used by the generator for its row count
    upstream_keys: tuple[str, ...]


_STEPS: tuple[_Step, ...] = (
    _Step("universities", "universities", "universities.meta.json",
          gen_universities, "n_universities", ()),
    _Step("students", "students", "students.meta.json",
          gen_students, "n_students", ("universities",)),
    _Step("marketing_campaigns", "marketing_rows", "marketing_campaigns.meta.json",
          gen_marketing, "n_marketing", ("universities",)),
    _Step("blockchain_transactions", "blockchain_transactions", "blockchain_transactions.meta.json",
          gen_blockchain, "n_transactions", ("universities", "students")),
    _Step("token_transactions", "token_transactions", "token_transactions.meta.json",
          gen_token, "n_token_transactions", ("students",)),
    _Step("defi_transactions", "defi_transactions", "defi_transactions.meta.json",
          gen_defi, "n_defi_transactions", ("universities", "students")),
    _Step("institutional_decisions", "decision_periods", "institutional_decisions.meta.json",
          gen_decisions, "n_periods", (
              "universities", "students", "marketing_campaigns",
              "blockchain_transactions", "token_transactions", "defi_transactions",
          )),
)


@dataclass(frozen=True)
class OrchestrationResult:
    """Summary returned by :func:`orchestrate`."""

    profile: str
    master_seed: int
    out_dir: Path
    manifest_path: Path
    datasets: dict[str, dict[str, Any]]
    skipped: tuple[str, ...]


def _dataset_fingerprint(
    *,
    dataset: str,
    profile: str,
    row_target: int,
    master_seed: int,
    config: dict,
) -> str:
    return config_hash(
        {
            "dataset": dataset,
            "profile": profile,
            "row_target": int(row_target),
            "master_seed": int(master_seed),
            "dataset_config": config,
        }
    )


def _is_reusable(
    *,
    meta_path: Path,
    csv_path: Path,
    fingerprint: str,
) -> bool:
    """Return True when the previously generated dataset can be reused."""
    if not meta_path.is_file() or not csv_path.is_file():
        return False
    try:
        meta = read_json(meta_path)
    except Exception:
        return False
    if meta.get("fingerprint") != fingerprint:
        return False
    stored = meta.get("checksum_sha256")
    if not stored:
        return False
    try:
        current = sha256_file(csv_path)
    except FileNotFoundError:
        return False
    return current == stored


def _row_target(profile_cfg: dict[str, Any], step: _Step) -> int:
    if step.row_key not in profile_cfg:
        raise KeyError(
            f"profile config missing '{step.row_key}' required by dataset "
            f"'{step.dataset}'."
        )
    return int(profile_cfg[step.row_key])


def orchestrate(
    *,
    profile: str,
    seed: int,
    config: dict,
    out_dir: str | Path,
    resume: bool = True,
    force: bool = False,
) -> OrchestrationResult:
    """Generate every dataset in order and return a summary.

    Parameters
    ----------
    profile:
        Profile name present in ``config['profiles']``.
    seed:
        Master seed. Child seeds for each dataset are derived via
        :func:`child_seed(seed, dataset_name)`.
    config:
        Full ``dataset_config.yaml`` contents. Passed to each generator.
    out_dir:
        Output directory. Created if missing.
    resume:
        If ``True`` (default), skip a dataset whose metadata fingerprint
        matches and whose CSV checksum is intact.
    force:
        If ``True``, ignore cached results and regenerate every dataset.
    """
    profile_cfg_map = config.get("profiles") or {}
    if profile not in profile_cfg_map:
        raise KeyError(
            f"Unknown profile '{profile}'. Available: {sorted(profile_cfg_map)}"
        )
    profile_cfg = profile_cfg_map[profile]

    output = Path(out_dir)
    ensure_dir(output)

    results: dict[str, dict[str, Any]] = {}
    skipped: list[str] = []

    for step in _STEPS:
        row_target = _row_target(profile_cfg, step)
        csv_path = output / _csv_filename_for(step.dataset)
        meta_path = output / step.meta_filename
        fingerprint = _dataset_fingerprint(
            dataset=step.dataset,
            profile=profile,
            row_target=row_target,
            master_seed=seed,
            config=config,
        )

        if resume and not force and _is_reusable(
            meta_path=meta_path, csv_path=csv_path, fingerprint=fingerprint
        ):
            meta = read_json(meta_path)
            results[step.dataset] = {
                "dataset": step.dataset,
                "path": str(csv_path),
                "row_count": int(meta.get("row_count", 0)),
                "checksum": meta.get("checksum_sha256", ""),
                "metadata_path": str(meta_path),
                "skipped": True,
            }
            skipped.append(step.dataset)
            continue

        upstream: dict[str, Path] = {
            key: Path(results[key]["path"]) for key in step.upstream_keys
        }

        # Derive a child seed from the master seed and dataset name.
        component_seed = child_seed(seed, step.dataset)
        # A fresh generator is passed to each generator. Note: passing a
        # Generator (not a seed) makes each generator's stream independent
        # of other datasets' consumption, because each child seed differs.
        import numpy as _np
        rng = _np.random.default_rng(component_seed)

        kwargs: dict[str, Any] = {
            "profile": profile,
            "config": config,
            "rng": rng,
            "out_dir": output,
            "upstream": upstream,
        }
        kwargs[step.row_arg] = row_target

        result = step.generator(**kwargs)

        # Post-process: rewrite metadata to include the fingerprint so that
        # the resume check works on the next run.
        meta = read_json(meta_path)
        meta["fingerprint"] = fingerprint
        meta["master_seed"] = int(seed)
        meta["child_seed"] = int(component_seed)
        write_json_atomic(meta, meta_path)

        result["skipped"] = False
        results[step.dataset] = result

    manifest_path = output / _MANIFEST_FILENAME
    manifest = {
        "profile": profile,
        "master_seed": int(seed),
        "out_dir": str(output),
        "datasets": {
            name: {
                "path": info["path"],
                "row_count": int(info.get("row_count", 0)),
                "checksum_sha256": info.get("checksum", ""),
                "metadata_path": info.get("metadata_path", ""),
                "skipped_this_run": bool(info.get("skipped", False)),
            }
            for name, info in results.items()
        },
        "skipped_this_run": skipped,
    }
    write_json_atomic(manifest, manifest_path)

    return OrchestrationResult(
        profile=profile,
        master_seed=int(seed),
        out_dir=output,
        manifest_path=manifest_path,
        datasets=results,
        skipped=tuple(skipped),
    )


def _csv_filename_for(dataset: str) -> str:
    mapping = {
        "universities": UNIVERSITIES.filename,
        "students": STUDENTS.filename,
        "marketing_campaigns": MARKETING_CAMPAIGNS.filename,
        "blockchain_transactions": BLOCKCHAIN_TRANSACTIONS.filename,
        "token_transactions": TOKEN_TRANSACTIONS.filename,
        "defi_transactions": DEFI_TRANSACTIONS.filename,
        "institutional_decisions": INSTITUTIONAL_DECISIONS.filename,
    }
    return mapping[dataset]