"""Run E1–E9 experiments from the command line.

Usage
-----
::

    python scripts/run_experiments.py --experiment all --profile lightweight
    python scripts/run_experiments.py --experiments 1 2 5 --profile standard
    python scripts/run_experiments.py --experiment 6 --models-root results/metrics

Dependencies
------------
Each experiment may have prerequisites:

- E1, E2, E3, E4, E5, E7, E8, E9 — no prerequisites beyond the generated
  dataset at ``data/synthetic/<profile>/``.
- E6 — requires E1, E2, E5 to have run and to have written ``.joblib``
  models under ``results/metrics/E{1,2,5}_*/models/``. If those are missing,
  E6 is attempted anyway; it will record the missing models in its own
  metadata and continue with whatever is available. The dispatcher records
  E6 as ``succeeded`` in that case if E6's own run did not raise.

Exit codes
----------
0 — every requested experiment's ``run()`` returned without raising.
1 — at least one requested experiment raised, or configuration was invalid.
"""

from __future__ import annotations

import argparse
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# ---- repository root bootstrap (Windows-safe) -----------------------------
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.utils.config_loader import load_all_configs
from src.utils.io_utils import write_json_atomic
from src.utils.logging_utils import RunContext
from src.utils.paths import ensure_dir, resolve

# Import experiment modules. Importing is cheap because they do not load
# data or fit models at import time.
from experiments import (
    experiment_01_engagement as e1,
    experiment_02_marketing as e2,
    experiment_03_blockchain as e3,
    experiment_04_tokenomics as e4,
    experiment_05_defi as e5,
    experiment_06_explainability as e6,
    experiment_07_integrated_dss as e7,
    experiment_08_robustness as e8,
    experiment_09_ablation as e9,
)


# Ordered by numeric ID for stable execution. ``all`` runs in this order.
_ORDERED: list[tuple[int, str, Any]] = [
    (1, "E1_engagement", e1),
    (2, "E2_marketing", e2),
    (3, "E3_blockchain", e3),
    (4, "E4_tokenomics", e4),
    (5, "E5_defi", e5),
    (6, "E6_explainability", e6),
    (7, "E7_integrated_dss", e7),
    (8, "E8_robustness", e8),
    (9, "E9_ablation", e9),
]

_BY_ID: dict[int, tuple[str, Any]] = {
    i: (name, mod) for i, name, mod in _ORDERED
}


def _parse_selection(args: argparse.Namespace) -> list[int]:
    if args.experiment is not None:
        if args.experiment.lower() == "all":
            return list(_BY_ID.keys())
        try:
            return [int(args.experiment)]
        except ValueError as exc:
            raise SystemExit(f"--experiment must be 'all' or an integer 1-9, got {args.experiment!r}") from exc
    if args.experiments:
        try:
            return [int(x) for x in args.experiments]
        except ValueError as exc:
            raise SystemExit(f"--experiments values must be integers, got {args.experiments}") from exc
    raise SystemExit("Specify either --experiment or --experiments.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run IPUBID-Syn experiments E1-E9.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--experiment", type=str, help="'all' or a single experiment ID (1-9).")
    group.add_argument("--experiments", nargs="+", type=str, help="List of experiment IDs.")
    parser.add_argument("--profile", default="lightweight")
    parser.add_argument(
        "--data-dir", default=None,
        help="Override data dir (defaults to data/synthetic/<profile>).",
    )
    parser.add_argument(
        "--results-root", default=None,
        help="Root for experiment outputs (defaults to results/metrics).",
    )
    parser.add_argument(
        "--models-root", default=None,
        help="Root for E1/E2/E5 model files used by E6 (defaults to results/metrics).",
    )
    parser.add_argument(
        "--seeds", nargs="+", type=int, default=None,
        help="Override seeds for every experiment.",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    selected = sorted(set(_parse_selection(args)))
    unknown = [i for i in selected if i not in _BY_ID]
    if unknown:
        raise SystemExit(f"Unknown experiment IDs: {unknown}. Valid: 1-9.")

    ctx = RunContext.start(
        prefix=f"run_experiments_{args.profile}", to_console=not args.quiet
    )
    logger = ctx.logger("run_experiments")

    configs = load_all_configs()
    data_dir = (
        Path(args.data_dir) if args.data_dir
        else resolve(f"data/synthetic/{args.profile}")
    )
    results_root = (
        Path(args.results_root) if args.results_root
        else resolve("results/metrics")
    )
    models_root = (
        Path(args.models_root) if args.models_root
        else results_root
    )
    ensure_dir(results_root)

    if not data_dir.is_dir():
        logger.error("Data directory not found: %s", data_dir)
        return 1

    logger.info(
        "Running experiments: %s (profile=%s)", selected, args.profile
    )

    per_exp: list[dict[str, Any]] = []
    n_failed = 0

    for exp_id in selected:
        name, module = _BY_ID[exp_id]
        exp_out = ensure_dir(results_root / f"E{exp_id}_{ctx.run_id}")
        logger.info("[E%d] %s -> %s", exp_id, name, exp_out)

        kwargs: dict[str, Any] = {
            "config": configs,
            "data_dir": data_dir,
            "output_dir": exp_out,
            "seed_override": args.seeds,
            "resume": args.resume,
            "logger": logger,
        }
        # E6 needs models_root explicitly.
        if exp_id == 6:
            kwargs["models_root"] = models_root

        try:
            result = module.run(**kwargs)
            logger.info("[E%d] OK: %s", exp_id, result)
            per_exp.append({
                "id": exp_id, "name": name, "status": "succeeded",
                "output_dir": str(exp_out), "result": result,
            })
        except Exception as exc:
            logger.error("[E%d] FAILED: %s", exp_id, exc)
            logger.debug(traceback.format_exc())
            per_exp.append({
                "id": exp_id, "name": name, "status": "failed",
                "output_dir": str(exp_out), "error": str(exc),
            })
            n_failed += 1

    manifest = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "run_id": ctx.run_id,
        "profile": args.profile,
        "selected": selected,
        "data_dir": str(data_dir),
        "results_root": str(results_root),
        "experiments": per_exp,
        "n_succeeded": len(per_exp) - n_failed,
        "n_failed": n_failed,
    }
    manifest_path = results_root / f"run_experiments_{ctx.run_id}.json"
    write_json_atomic(manifest, manifest_path)
    logger.info(
        "Experiments run: %d succeeded, %d failed. Manifest: %s",
        len(per_exp) - n_failed, n_failed, manifest_path,
    )

    return 0 if n_failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())