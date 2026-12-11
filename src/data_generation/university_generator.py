"""Dataset A — synthetic Indian private university institutional profiles.

Design notes
------------
- A latent ``quality`` variable is drawn once per university (Beta(5, 3)) and
  is **never written to disk**. All three readiness scores are noisy transforms
  of it. Downstream generators correlate with the observable readiness scores,
  not with the hidden latent. This preserves a realistic "unobserved
  confounder" structure while keeping the CSV self-contained.
- University names always begin with ``"Synthetic "`` so no row can be
  confused with a real institution.
- Region is derived deterministically from state; institution_size is derived
  deterministically from enrollment_capacity. Both derivations are documented
  in ``docs/data_dictionary.md``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..utils.hashing import sha256_file
from ..utils.io_utils import write_csv_atomic, write_json_atomic
from .schema import (
    INDIA_STATES,
    INSTITUTION_SIZES,
    UNIVERSITIES,
    UNIVERSITY_TYPES,
)

_STATE_TO_REGION: dict[str, str] = {
    "Delhi": "North",
    "Haryana": "North",
    "Himachal Pradesh": "North",
    "Punjab": "North",
    "Rajasthan": "North",
    "Uttarakhand": "North",
    "Andhra Pradesh": "South",
    "Karnataka": "South",
    "Kerala": "South",
    "Tamil Nadu": "South",
    "Telangana": "South",
    "Bihar": "East",
    "Jharkhand": "East",
    "Odisha": "East",
    "West Bengal": "East",
    "Goa": "West",
    "Gujarat": "West",
    "Maharashtra": "West",
    "Chhattisgarh": "Central",
    "Madhya Pradesh": "Central",
    "Uttar Pradesh": "Central",
    "Assam": "Northeast",
}

_NAME_ROOTS: tuple[str, ...] = (
    "Arya", "Bharat", "Chandra", "Devi", "Eshan", "Ganga", "Himalaya",
    "Indra", "Jyoti", "Kaveri", "Lakshmi", "Mahesh", "Nalanda", "Omkar",
    "Prithvi", "Ravi", "Saraswati", "Tejas", "Uday", "Vasudha", "Yamuna",
    "Zenith", "Anand", "Bodhi", "Chaitanya",
)
_NAME_SUFFIXES: tuple[str, ...] = (
    "University", "Institute of Technology", "Global University",
    "Institute of Management", "Academy",
)


def _size_from_capacity(capacity: int) -> str:
    if capacity < 10_000:
        return "Small"
    if capacity < 30_000:
        return "Medium"
    return "Large"


def generate(
    *,
    profile: str,
    n_universities: int,
    config: dict,
    rng: np.random.Generator,
    out_dir: Path,
    upstream: dict[str, Path] | None = None,  # unused; kept for uniform signature
) -> dict:
    """Generate ``universities.csv`` and return a result descriptor.

    Parameters
    ----------
    profile:
        Profile name (``"lightweight"``, ``"standard"``, ``"extended"``).
    n_universities:
        Number of synthetic universities to generate.
    config:
        Full ``dataset_config.yaml`` contents (provides ``noise`` block).
    rng:
        Seeded ``numpy.random.Generator`` for this dataset.
    out_dir:
        Output directory for the CSV and metadata JSON.
    upstream:
        Unused. Present so every generator has the same call signature.
    """
    n = int(n_universities)
    if n <= 0:
        raise ValueError(f"n_universities must be positive, got {n}")

    noise_cfg = config.get("noise", {})
    dm_sd = float(noise_cfg.get("digital_maturity_score_sd", 0.04))

    # Latent institutional quality — never written.
    quality = rng.beta(a=5.0, b=3.0, size=n)

    # State sampled uniformly; region derived deterministically.
    state_idx = rng.integers(0, len(INDIA_STATES), size=n)
    states = np.array([INDIA_STATES[i] for i in state_idx], dtype=object)
    regions = np.array([_STATE_TO_REGION[s] for s in states], dtype=object)

    types = rng.choice(UNIVERSITY_TYPES, size=n, p=[0.50, 0.30, 0.20])

    # Enrollment capacity: gamma-distributed, scaled by quality.
    raw_capacity = 3000.0 + rng.gamma(shape=2.5, scale=8000.0, size=n) * (
        0.5 + quality
    )
    capacity = np.clip(raw_capacity.round(), 3000, 60_000).astype("int64")
    sizes = np.array([_size_from_capacity(int(c)) for c in capacity], dtype=object)

    # Marketing budget: proportional to capacity and quality, plus noise.
    log_noise = rng.lognormal(mean=10.0, sigma=0.40, size=n)
    budget = 50_000.0 + capacity * (10.0 + 40.0 * quality) + log_noise
    budget = np.clip(budget, 50_000.0, 5_000_000.0)

    # Three readiness scores: noisy transforms of the shared latent.
    digital_maturity = np.clip(
        0.30 + 0.50 * quality + rng.normal(0.0, dm_sd, size=n), 0.0, 1.0
    )
    blockchain_readiness = np.clip(
        0.20 + 0.60 * quality + rng.normal(0.0, dm_sd, size=n), 0.0, 1.0
    )
    institutional_engagement = np.clip(
        0.30 + 0.40 * quality + rng.normal(0.0, dm_sd, size=n), 0.0, 1.0
    )

    # Names — always prefixed with "Synthetic".
    roots = rng.choice(_NAME_ROOTS, size=n)
    suffixes = rng.choice(_NAME_SUFFIXES, size=n)
    names = [f"Synthetic {r} {s}" for r, s in zip(roots, suffixes)]

    ids = [f"U-{i + 1:04d}" for i in range(n)]

    df = pd.DataFrame(
        {
            "university_id": ids,
            "university_name": names,
            "university_state": states,
            "university_region": regions,
            "university_type": types,
            "institution_size": sizes,
            "enrollment_capacity": capacity,
            "marketing_budget": np.round(budget, 2),
            "digital_maturity_score": np.round(digital_maturity, 4),
            "blockchain_readiness_score": np.round(blockchain_readiness, 4),
            "institutional_engagement_score": np.round(institutional_engagement, 4),
        }
    )

    # Cast to the declared dtypes from the schema.
    for col, dtype in UNIVERSITIES.dtype_map().items():
        df[col] = df[col].astype(dtype)

    out_path = Path(out_dir) / UNIVERSITIES.filename
    write_csv_atomic(df, out_path, float_format="%.6f")

    meta = {
        "dataset": "universities",
        "profile": profile,
        "row_count": int(len(df)),
        "columns": list(df.columns),
        "checksum_sha256": sha256_file(out_path),
        "filename": UNIVERSITIES.filename,
        "config_fingerprint": {
            "digital_maturity_score_sd": dm_sd,
        },
    }
    meta_path = Path(out_dir) / "universities.meta.json"
    write_json_atomic(meta, meta_path)

    return {
        "dataset": "universities",
        "path": str(out_path),
        "row_count": int(len(df)),
        "checksum": meta["checksum_sha256"],
        "metadata_path": str(meta_path),
    }