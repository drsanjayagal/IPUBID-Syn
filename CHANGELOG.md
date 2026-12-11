# Changelog

All notable changes to IPUBID-Syn are documented in this file.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the
project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

#### Phase 1 — Architecture (planning only, no source files)
- Architecture review and layered dependency map with anti-cycle rules.
- Interface contracts for generators, models, and experiments.
- Complete 149-file manifest in `PROJECT_FILE_MANIFEST.md`.
- Development sequence with phase gates.
- Windows 10/11 and Python 3.12 compatibility assessment.
- 12 GB RAM feasibility assessment for lightweight, standard, and extended profiles.

#### Phase 2 — Foundation
- `README.md`, `LICENSE`, `CITATION.cff`, `CONTRIBUTING.md`, `CHANGELOG.md`.
- `.gitignore`, `requirements.txt`, `requirements-dev.txt`, `environment.yml`.
- `pyproject.toml`, `PROJECT_FILE_MANIFEST.md`.
- Five configuration files under `config/`.
- Directory placeholders under `data/`, `results/`, `models/`, `reports/`.
- Utility layer: `src/utils/{paths,logging_utils,config_loader,seed_utils,io_utils,hashing}.py`.

#### Phase 3 — Synthetic data generation
- `src/data_generation/schema.py`: authoritative column contract.
- Generators for universities, students, marketing, blockchain, token, DeFi, and institutional decisions.
- `dataset_orchestrator.py`: ordered generation with resume support.
- `scripts/validate_dataset.py`: schema, referential-integrity, and chain validation.

#### Phase 4 — Blockchain simulation
- `src/blockchain/{transaction,block,blockchain,smart_contract,ledger_validator,integrity_checker}.py`.
- `tests/test_blockchain.py`.

#### Phase 5 — Domain analytics
- `src/marketing/`, `src/tokenomics/`, `src/defi/` — descriptive analytics over the generated data.

#### Phase 6 — ML core
- Feature engineering: `preprocessing`, `feature_builder`, `feature_selection`, `leakage_detection`.
- Models: classification, regression, anomaly, clustering, ensembles, plus optional graph/temporal wrappers.
- Explainability: SHAP (tree/linear only), permutation importance, partial dependence, explanation report.
- Decision support: decision engine (single canonical rule), MCDA/TOPSIS, optimization, recommendations.
- Evaluation: classification, regression, anomaly, clustering, model comparison.

#### Phase 7 — Experiments
- `experiments/experiment_01` through `experiment_09`.
- `scripts/run_experiments.py` — lazy dispatcher.

#### Recovery (post-delivery)
- Re-emitted missing files: `LICENSE`, `CITATION.cff`, `CHANGELOG.md`, `src/__init__.py`,
  `src/utils/__init__.py`, `src/data_generation/__init__.py`, `src/data_generation/decision_generator.py`,
  `src/data_generation/dataset_orchestrator.py`, `data/processed/.gitkeep`,
  `src/explainability/partial_dependence.py`, `experiments/__init__.py`.
- Fixed `scripts/run_experiments.py` to use lazy per-experiment imports (a missing
  `partial_dependence.py` was breaking the whole dispatcher).

### Notes
- No source module has been executed yet in the current delivery cycle.
- No performance result exists.
- Commands documented in `README.md` become executable as modules reach `INTEGRATED` status.

## [0.1.0] — Unreleased

Initial development version. Not yet released.