#!/usr/bin/env python3
"""
run_all_seeds.py - Corrected for the actual IPUBID-Syn layout.

Confirmed facts from diagnostics:
  * orchestrator entry point: orchestrate(profile, seed, config, out_dir, force=True)
  * runner CLI: run_experiments.py --experiment {all|1-9} --profile P --seeds S [S ...]
  * runner does NOT write a usable seed into every run_metadata.json,
    so we tag each newly created results folder with a seed.txt sidecar
  * config lives in config/dataset_config.yaml

Usage:
  python scripts/run_all_seeds.py --diagnose
  python scripts/run_all_seeds.py --dry-run
  python scripts/run_all_seeds.py --seeds 42 --profiles lightweight --experiments 1
  python scripts/run_all_seeds.py
"""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

# --- CRITICAL: put repo root on sys.path so 'src' imports work -----------
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

SEEDS = [42, 43, 44, 45, 46]
PROFILES = ["lightweight", "standard"]
DATASET_CONFIG_PATH = REPO_ROOT / "config" / "dataset_config.yaml"
METRICS_ROOT = REPO_ROOT / "results" / "metrics"


# ---------------------------------------------------------------------------
def load_dataset_config():
    """Load the YAML dataset config as a plain dict."""
    try:
        import yaml
    except ImportError:
        print("ERROR: PyYAML not installed. Run: pip install pyyaml")
        sys.exit(1)
    if not DATASET_CONFIG_PATH.exists():
        print(f"ERROR: {DATASET_CONFIG_PATH} not found")
        sys.exit(1)
    with open(DATASET_CONFIG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def generate_data(profile, seed, force=True):
    """Call orchestrate() from dataset_orchestrator with force=True."""
    from src.data_generation.dataset_orchestrator import orchestrate
    config = load_dataset_config()
    out_dir = Path("data") / "synthetic" / profile

    print(f"  orchestrate(profile={profile!r}, seed={seed}, "
          f"force={force}, out_dir={out_dir})")
    result = orchestrate(
        profile=profile,
        seed=seed,
        config=config,
        out_dir=out_dir,
        resume=False,
        force=force,
    )
    print(f"  generated {len(result.datasets)} datasets; "
          f"skipped={list(result.skipped)}")
    return True


def snapshot_metrics_dirs():
    """Return the set of folder names currently under results/metrics."""
    if not METRICS_ROOT.exists():
        return set()
    return {p.name for p in METRICS_ROOT.iterdir() if p.is_dir()}


def tag_folders_with_seed(new_folder_names, seed):
    """Write seed.txt into each new folder and patch run_metadata.json."""
    for name in sorted(new_folder_names):
        folder = METRICS_ROOT / name
        try:
            (folder / "seed.txt").write_text(str(seed), encoding="utf-8")
        except Exception as e:
            print(f"  WARN: could not write seed.txt in {name}: {e}")
        meta_path = folder / "run_metadata.json"
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                changed = False
                if "seed" not in meta:
                    meta["seed"] = seed; changed = True
                if "profile" not in meta:
                    meta["profile"] = None  # filled below by caller
                    changed = True
                if changed:
                    meta_path.write_text(json.dumps(meta, indent=2),
                                         encoding="utf-8")
            except Exception:
                pass


def archive_data(profile, seed):
    src = Path("data") / "synthetic" / profile
    dst = Path("data") / "synthetic" / f"{profile}_seed{seed}"
    if not src.exists():
        print(f"  WARN: {src} missing; cannot archive")
        return
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    print(f"  archived -> {dst}")


def run_experiments(profile, seed, experiments="all"):
    before = snapshot_metrics_dirs()
    cmd = [
        sys.executable, "scripts/run_experiments.py",
        "--experiment", str(experiments),
        "--profile", profile,
        "--seeds", str(seed),
    ]
    print(">", " ".join(cmd))
    subprocess.run(cmd, check=True)
    after = snapshot_metrics_dirs()
    new_folders = after - before
    print(f"  new result folders: {len(new_folders)}")
    tag_folders_with_seed(new_folders, seed)
    return len(new_folders)


def diagnose():
    print("=" * 72)
    print("Diagnostic")
    print("=" * 72)
    print(f"CWD: {Path.cwd()}")
    print(f"REPO_ROOT: {REPO_ROOT}")
    print(f"DATASET_CONFIG: {DATASET_CONFIG_PATH} "
          f"({'OK' if DATASET_CONFIG_PATH.exists() else 'MISSING'})")

    # Show one folder's aggregate_metrics.csv header (if any new-style exists)
    print("\nNew result folders under results/metrics:")
    for p in sorted(METRICS_ROOT.iterdir()) if METRICS_ROOT.exists() else []:
        if p.is_dir() and not p.name.startswith("_"):
            print(f"  {p.name}")

    # Try loading orchestrator to confirm import works
    print("\nImport test:")
    try:
        from src.data_generation.dataset_orchestrator import orchestrate
        print("  orchestrate imported OK")
    except Exception as e:
        print(f"  import failed: {e}")

    print("\nConfig preview (keys):")
    try:
        cfg = load_dataset_config()
        print(f"  top-level keys: {list(cfg.keys())}")
        if "profiles" in cfg and isinstance(cfg["profiles"], dict):
            print(f"  profiles: {list(cfg['profiles'].keys())}")
        for k, v in cfg.items():
            if isinstance(v, dict) and "lightweight" in v:
                print(f"  {k}: has lightweight+standard profiles")
    except Exception as e:
        print(f"  config load failed: {e}")
    print("=" * 72)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--diagnose", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    ap.add_argument("--profiles", nargs="+", default=PROFILES)
    ap.add_argument("--experiments", default="all",
                    help="'all' or '1'..'9' or space-separated list")
    args = ap.parse_args()

    if args.diagnose:
        diagnose()
        return

    if args.dry_run:
        print("DRY RUN:")
        for p in args.profiles:
            for s in args.seeds:
                print(f"  [{p} seed={s}]  orchestrate(force=True) -> "
                      f"run_experiments --experiment {args.experiments} "
                      f"--profile {p} --seeds {s} -> archive")
        return

    for profile in args.profiles:
        for seed in args.seeds:
            print(f"\n{'=' * 72}\nPROFILE={profile}  SEED={seed}\n{'=' * 72}")
            print("[1/3] generate dataset (force=True)")
            try:
                generate_data(profile, seed, force=True)
            except Exception as e:
                print(f"  FAILED: {e}")
                sys.exit(1)
            print("[2/3] run experiments")
            run_experiments(profile, seed, args.experiments)
            print("[3/3] archive dataset")
            archive_data(profile, seed)

    print("\nAll runs complete. Next:")
    print("  python scripts/aggregate_across_seeds.py")
    print("  python revise_figures.py")


if __name__ == "__main__":
    main()