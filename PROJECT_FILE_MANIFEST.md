# PROJECT_FILE_MANIFEST

Authoritative file manifest for IPUBID-Syn. Status is advanced only with evidence.

## Status legend

| Status | Meaning |
|---|---|
| `NOT_STARTED` | Not yet generated |
| `GENERATED` | Source written; not yet integrated or executed |
| `INTEGRATED` | Imports resolve and module participates in the pipeline |
| `TESTED` | Executed successfully against tests or real data |
| `VERIFIED` | Executed, tested, and reconciled in the full pipeline |

**Global status:** No file is `VERIFIED`. No experiment has been executed. No performance result exists.

## Layer map
L1 src/utils/ depends on stdlib/external only
L2 config/ + src/data_generation/schema.py depends on L1
L3 generators + blockchain primitives depends on L1, L2
L4 domain analytics + feature engineering depends on L1, L2, L3
L5 models depends on L1
L6 evaluation, explainability, statistics depends on L1, L5 (interfaces only)
L7 decision_support depends on L5, L6
L8 experiments depends on L1–L7
L9 visualization, scripts depends on L1–L8
L10 tests, docs, reports


## Manifest

| # | Path | Purpose | Gen | Int | Test |
|---|---|---|---|---|---|
| 001 | `README.md` | Project overview and pipeline interface | GENERATED | NOT_STARTED | NOT_STARTED |
| 002 | `LICENSE` | MIT license | GENERATED | NOT_STARTED | NOT_STARTED |
| 003 | `CITATION.cff` | Citation metadata | GENERATED | NOT_STARTED | NOT_STARTED |
| 004 | `CONTRIBUTING.md` | Contribution and integrity rules | GENERATED | NOT_STARTED | NOT_STARTED |
| 005 | `CHANGELOG.md` | Version history | GENERATED | NOT_STARTED | NOT_STARTED |
| 006 | `.gitignore` | Exclude generated artifacts | GENERATED | NOT_STARTED | NOT_STARTED |
| 007 | `requirements.txt` | Runtime dependencies | GENERATED | NOT_STARTED | NOT_STARTED |
| 008 | `requirements-dev.txt` | Dev dependencies | GENERATED | NOT_STARTED | NOT_STARTED |
| 009 | `pyproject.toml` | Build and tool configuration | GENERATED | NOT_STARTED | NOT_STARTED |
| 010 | `environment.yml` | Conda environment | GENERATED | NOT_STARTED | NOT_STARTED |
| 011 | `PROJECT_FILE_MANIFEST.md` | This manifest | GENERATED | NOT_STARTED | NOT_STARTED |
| 012 | `config/config.yaml` | Global paths, seeds, runtime | GENERATED | NOT_STARTED | NOT_STARTED |
| 013 | `config/dataset_config.yaml` | Profiles and generation parameters | GENERATED | NOT_STARTED | NOT_STARTED |
| 014 | `config/model_config.yaml` | Model hyperparameters and CV | GENERATED | NOT_STARTED | NOT_STARTED |
| 015 | `config/experiment_config.yaml` | E1–E9 definitions | GENERATED | NOT_STARTED | NOT_STARTED |
| 016 | `config/visualization_config.yaml` | Figure style and export settings | GENERATED | NOT_STARTED | NOT_STARTED |
| 017 | `data/raw/.gitkeep` | Preserve directory | GENERATED | NOT_STARTED | NOT_STARTED |
| 018 | `data/processed/.gitkeep` | Preserve directory | GENERATED | NOT_STARTED | NOT_STARTED |
| 019 | `data/synthetic/.gitkeep` | Preserve directory | GENERATED | NOT_STARTED | NOT_STARTED |
| 020 | `data/metadata/.gitkeep` | Preserve directory | GENERATED | NOT_STARTED | NOT_STARTED |
| 021 | `src/__init__.py` | Package root and version | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 022 | `src/utils/__init__.py` | Utility exports | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 023 | `src/utils/paths.py` | Repo-root and path resolution | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 024 | `src/utils/logging_utils.py` | Logging and run IDs | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 025 | `src/utils/config_loader.py` | YAML load, validate, hash | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 026 | `src/utils/seed_utils.py` | Deterministic seed factory | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 027 | `src/utils/io_utils.py` | Chunked and atomic I/O | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 028 | `src/utils/hashing.py` | SHA-256 and chain hashing | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 029 | `src/data_generation/__init__.py` | Generator exports | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 030 | `src/data_generation/schema.py` | Column contracts and roles | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 031 | `src/data_generation/university_generator.py` | Dataset A | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 032 | `src/data_generation/student_generator.py` | Dataset B | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 033 | `src/data_generation/marketing_generator.py` | Dataset C | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 034 | `src/data_generation/blockchain_generator.py` | Dataset D | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 035 | `src/data_generation/token_generator.py` | Dataset E | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 036 | `src/data_generation/defi_generator.py` | Dataset F | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 037 | `src/data_generation/decision_generator.py` | Dataset G | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 038 | `src/data_generation/dataset_orchestrator.py` | Ordered generation and metadata | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 039 | `src/blockchain/__init__.py` | Blockchain exports | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 040 | `src/blockchain/block.py` | Block structure and Merkle root | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 041 | `src/blockchain/transaction.py` | Transaction hashing and validation | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 042 | `src/blockchain/blockchain.py` | Chain construction and queries | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 043 | `src/blockchain/smart_contract.py` | Simulated contract state machine | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 044 | `src/blockchain/ledger_validator.py` | Full-chain and FK verification | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 045 | `src/blockchain/integrity_checker.py` | Tamper detection and checksums | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 046 | `src/marketing/__init__.py` | Marketing exports | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 047 | `src/marketing/campaign_analytics.py` | Channel and campaign aggregation | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 048 | `src/marketing/conversion_analysis.py` | Funnel and conversion analysis | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 049 | `src/marketing/engagement_analysis.py` | Engagement indices | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 050 | `src/marketing/marketing_roi.py` | ROI and budget efficiency | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 051 | `src/tokenomics/__init__.py` | Tokenomics exports | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 052 | `src/tokenomics/token_engine.py` | Issuance and circulation | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 053 | `src/tokenomics/reward_engine.py` | Reward rules and effectiveness | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 054 | `src/tokenomics/loyalty_analytics.py` | Participation and retention | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 055 | `src/tokenomics/token_evaluation.py` | Adoption, velocity, concentration | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 056 | `src/defi/__init__.py` | DeFi exports | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 057 | `src/defi/liquidity_analysis.py` | Liquidity and volatility analysis | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 058 | `src/defi/risk_engine.py` | Risk scoring and features | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 059 | `src/defi/anomaly_analysis.py` | DeFi anomaly detection | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 060 | `src/defi/defi_evaluation.py` | Risk-model evaluation | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 061 | `src/feature_engineering/__init__.py` | FE exports | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 062 | `src/feature_engineering/preprocessing.py` | Cleaning and split-safe pipelines | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 063 | `src/feature_engineering/feature_builder.py` | Declarative feature groups | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 064 | `src/feature_engineering/feature_selection.py` | Selection methods | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 065 | `src/feature_engineering/leakage_detection.py` | Leakage detection | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 066 | `src/models/__init__.py` | Model registry | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 067 | `src/models/classification_models.py` | Classification factories | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 068 | `src/models/regression_models.py` | Regression factories | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 069 | `src/models/anomaly_models.py` | Anomaly factories | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 070 | `src/models/clustering_models.py` | Clustering factories | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 071 | `src/models/ensemble_models.py` | Voting and stacking | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 072 | `src/models/graph_models.py` | Optional graph features and GNN | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 073 | `src/models/temporal_models.py` | Optional LSTM wrapper | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 074 | `src/explainability/__init__.py` | XAI exports | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 075 | `src/explainability/shap_analysis.py` | SHAP global and local | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 076 | `src/explainability/permutation_importance.py` | Permutation importance | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 077 | `src/explainability/partial_dependence.py` | PDP and ICE | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 078 | `src/explainability/explanation_report.py` | Explanation reports | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 079 | `src/decision_support/__init__.py` | DSS exports | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 080 | `src/decision_support/decision_engine.py` | Decision rules and model mapping | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 081 | `src/decision_support/multicriteria_analysis.py` | Weighted scoring and TOPSIS | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 082 | `src/decision_support/optimization.py` | Resource allocation | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 083 | `src/decision_support/recommendation_engine.py` | Per-university recommendations | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 084 | `src/evaluation/__init__.py` | Evaluation exports | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 085 | `src/evaluation/classification_metrics.py` | Classification metrics | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 086 | `src/evaluation/regression_metrics.py` | Regression metrics | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 087 | `src/evaluation/anomaly_metrics.py` | Anomaly metrics | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 088 | `src/evaluation/clustering_metrics.py` | Clustering metrics | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 089 | `src/evaluation/model_comparison.py` | Comparison tables | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 090 | `src/statistical_analysis/__init__.py` | Statistics exports | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 091 | `src/statistical_analysis/cross_validation.py` | Stratified, temporal, group CV | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 092 | `src/statistical_analysis/confidence_intervals.py` | Bootstrap and t CIs | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 093 | `src/statistical_analysis/hypothesis_testing.py` | Wilcoxon, McNemar, Holm | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 094 | `src/statistical_analysis/effect_size.py` | Effect sizes | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 095 | `src/statistical_analysis/robustness_analysis.py` | Sensitivity analyses | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 096 | `src/visualization/__init__.py` | Visualization exports | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 097 | `src/visualization/dataset_visualization.py` | Dataset figures | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 098 | `src/visualization/model_visualization.py` | ROC, PR, confusion matrices | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 099 | `src/visualization/shap_visualization.py` | SHAP figures | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 100 | `src/visualization/statistical_visualization.py` | CI and test figures | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 101 | `src/visualization/publication_figures.py` | 600 DPI export | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 102 | `experiments/experiment_01_engagement.py` | E1 | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 103 | `experiments/experiment_02_marketing.py` | E2 | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 104 | `experiments/experiment_03_blockchain.py` | E3 | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 105 | `experiments/experiment_04_tokenomics.py` | E4 | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 106 | `experiments/experiment_05_defi.py` | E5 | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 107 | `experiments/experiment_06_explainability.py` | E6 | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 108 | `experiments/experiment_07_integrated_dss.py` | E7 | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 109 | `experiments/experiment_08_robustness.py` | E8 | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 110 | `experiments/experiment_09_ablation.py` | E9 | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 111 | `scripts/generate_dataset.py` | Dataset CLI | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 112 | `scripts/validate_dataset.py` | Validation CLI | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 113 | `scripts/train_models.py` | Training CLI | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 114 | `scripts/run_experiments.py` | Experiment dispatch | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 115 | `scripts/statistical_analysis.py` | Statistics CLI | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 116 | `scripts/generate_figures.py` | Figure CLI | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 117 | `scripts/generate_tables.py` | Table CLI | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 118 | `scripts/run_complete_pipeline.py` | End-to-end pipeline | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 119 | `notebooks/01_dataset_exploration.ipynb` | Dataset exploration | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 120 | `notebooks/02_blockchain_analysis.ipynb` | Ledger exploration | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 121 | `notebooks/03_marketing_analysis.ipynb` | Marketing exploration | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 122 | `notebooks/04_ml_experiments.ipynb` | ML walkthrough | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 123 | `notebooks/05_results_analysis.ipynb` | Results review | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 124 | `tests/conftest.py` | Shared fixtures | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 125 | `tests/test_data_generation.py` | Generator tests | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 126 | `tests/test_blockchain.py` | Blockchain tests | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 127 | `tests/test_data_integrity.py` | Schema and integrity tests | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 128 | `tests/test_models.py` | Model tests | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 129 | `tests/test_no_leakage.py` | Leakage tests | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 130 | `tests/test_statistical_analysis.py` | Statistics tests | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 131 | `tests/test_pipeline.py` | End-to-end smoke test | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 132 | `docs/methodology.md` | Research design | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 133 | `docs/dataset_documentation.md` | Dataset and mechanisms | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 134 | `docs/experimental_protocol.md` | Protocol for E1–E9 | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 135 | `docs/mathematical_formulation.md` | Formal definitions | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 136 | `docs/reproducibility.md` | Reproduction steps | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 137 | `docs/limitations.md` | Limitations and caveats | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 138 | `docs/data_dictionary.md` | Column dictionary | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 139 | `results/metrics/.gitkeep` | Preserve directory | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 140 | `results/statistical_tests/.gitkeep` | Preserve directory | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 141 | `results/model_comparison/.gitkeep` | Preserve directory | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 142 | `results/figures/.gitkeep` | Preserve directory | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 143 | `results/tables/.gitkeep` | Preserve directory | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 144 | `results/logs/.gitkeep` | Preserve directory | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 145 | `models/trained/.gitkeep` | Preserve directory | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 146 | `models/metadata/.gitkeep` | Preserve directory | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 147 | `reports/experimental_summary.md` | Generated experiment summary | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 148 | `reports/manuscript_tables/.gitkeep` | Preserve directory | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| 149 | `reports/manuscript_figures/.gitkeep` | Preserve directory | NOT_STARTED | NOT_STARTED | NOT_STARTED |

## Counts

| Status | Count |
|---|---|
| GENERATED | 20 |
| NOT_STARTED | 129 |
| INTEGRATED | 0 |
| TESTED | 0 |
| VERIFIED | 0 |
| **Total** | **149** |

## Update log

| Date | Change |
|---|---|
| Phase 1 | Manifest established; all files `NOT_STARTED` |
| Phase 2 (partial) | Files 001–020 `GENERATED` |