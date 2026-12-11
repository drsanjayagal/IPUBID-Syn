# IPUBID-Syn

**A Machine Learning-Based Blockchain Decision Support Framework for Digital Marketing and DeFi in Indian Private Universities Using Synthetic Data**

Repository: https://github.com/drsanjayagal/IPUBID-Syn
Dataset: Indian Private University Blockchain Intelligence Dataset (IPUBID-Syn)

---

## Implementation status

This repository is under active construction. Source modules are generated, integrated,
and tested progressively. The authoritative per-file status is maintained in
[`PROJECT_FILE_MANIFEST.md`](PROJECT_FILE_MANIFEST.md).

| Phase | Scope | Status |
|---|---|---|
| 1 | Architecture, dependency map, file manifest | Complete |
| 2 | Foundation: metadata, configuration, utilities | In progress |
| 3 | Synthetic data generation | Not started |
| 4 | Blockchain simulation | Not started |
| 5 | Domain analytics (marketing, tokenomics, DeFi) | Not started |
| 6 | Machine learning, explainability, evaluation, decision support | Not started |
| 7 | Experiments E1–E9 | Not started |
| 8 | Statistical validation | Not started |
| 9 | Visualization, tables, documentation | Not started |
| 10 | Test suite | Not started |
| 11 | Full integration and reconciliation | Not started |
| 12 | GitHub publication | Not started |

Commands shown below describe the intended interface. They become executable as the
corresponding modules reach `INTEGRATED` status. Do not treat any command as verified
until its manifest entry is `TESTED` or `VERIFIED`.

---

## Overview

IPUBID-Syn is a research software framework and synthetic dataset generator for studying
machine-learning-driven decision support in blockchain-enabled higher-education ecosystems.
It integrates seven analytical domains:

1. Blockchain-enabled digital marketing analytics.
2. Student engagement and behavioural analytics.
3. Token-based loyalty and incentive mechanisms.
4. Blockchain transaction intelligence.
5. DeFi-inspired financial risk analytics.
6. Explainable artificial intelligence.
7. Institutional decision support.

The framework is designed to produce **genuine computational experimental evidence** from
executed code. No performance figure, statistical test result, confidence interval, or
figure in any output is hand-authored.

## Research questions

| ID | Question |
|---|---|
| RQ1 | How effectively can machine learning predict student engagement and marketing conversion in blockchain-enabled higher education ecosystems? |
| RQ2 | Can blockchain transaction analytics improve anomaly detection and institutional transaction transparency? |
| RQ3 | How do simulated token-based loyalty mechanisms relate to student engagement and retention? |
| RQ4 | Can machine learning identify risk patterns in DeFi-inspired financial transactions? |
| RQ5 | How can explainable AI improve the transparency and reliability of institutional decision support? |
| RQ6 | Does an integrated multi-domain framework outperform appropriately defined individual analytical baselines? |

## Synthetic data statement

All records in IPUBID-Syn are **programmatically generated**. They do not describe any real
student, university, wallet, transaction, or financial activity. University names are
synthetic identifiers, not fabricated real-world institutional records. Findings derived
from this dataset are **simulated findings** and must be reported as such. No output of
this repository constitutes real-world empirical evidence about Indian private universities,
blockchain markets, or DeFi protocols.

## Repository layout

IPUBID-Syn/
├── config/ YAML configuration (global, dataset, model, experiment, visualization)
├── data/ Generated datasets and metadata (git-ignored)
├── src/ Source package
│ ├── utils/ Paths, logging, config loading, seeding, I/O, hashing
│ ├── data_generation/ Dataset A–G generators and orchestrator
│ ├── blockchain/ Blocks, transactions, chain, contracts, validators
│ ├── marketing/ Campaign, conversion, engagement, ROI analytics
│ ├── tokenomics/ Token engine, rewards, loyalty, evaluation
│ ├── defi/ Liquidity, risk, anomaly, evaluation
│ ├── feature_engineering/ Preprocessing, feature building, selection, leakage detection
│ ├── models/ Classification, regression, anomaly, clustering, ensembles, optional graph/temporal
│ ├── explainability/ SHAP, permutation importance, partial dependence, reports
│ ├── decision_support/ Decision engine, MCDA, optimization, recommendations
│ ├── evaluation/ Classification, regression, anomaly, clustering metrics
│ ├── statistical_analysis/ CV, CIs, hypothesis tests, effect sizes, robustness
│ └── visualization/ Dataset, model, SHAP, statistical, and publication figures
├── experiments/ E1–E9 executables
├── scripts/ Pipeline entry points
├── notebooks/ Exploratory and results notebooks
├── tests/ pytest suite
├── docs/ Methodology, dataset documentation, protocol, reproducibility
├── results/ Metrics, tests, figures, tables, logs (git-ignored)
├── models/ Trained artifacts and metadata (git-ignored)
└── reports/ Generated summaries and manuscript assets


See [`PROJECT_FILE_MANIFEST.md`](PROJECT_FILE_MANIFEST.md) for the complete 149-file manifest.

## Requirements

- Windows 10/11 (primary target), Python 3.12
- CPU-first; approximately 12 GB RAM is sufficient for the `standard` profile
- GPU not required; optional and never mandatory
- No internet access required for core experimental execution

## Installation

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .

Development and test dependencies:

pip install -r requirements-dev.txt

Pipeline commands

# 1. Generate the synthetic dataset
python scripts/generate_dataset.py --profile standard --seed 42

# 2. Validate schema, referential integrity, and hash chains
python scripts/validate_dataset.py

# 3. Train configured models
python scripts/train_models.py --profile standard

# 4. Run experiments (individual or all)
python scripts/run_experiments.py --experiment all

# 5. Statistical validation
python scripts/statistical_analysis.py

# 6. Figures and tables
python scripts/generate_figures.py
python scripts/generate_tables.py

# 7. End-to-end pipeline
python scripts/run_complete_pipeline.py --profile standard --seed 42

Recommended first run (smoke test, under 15 minutes on a typical CPU machine):

python scripts/run_complete_pipeline.py --profile lightweight --seed 42

Contact


**Integration:** Entry point for human readers; referenced by `CITATION.cff`, `CONTRIBUTING.md`, and `docs/*`. Reconciled against implementation in Phase 11.

**Validation:** `Get-Content README.md -TotalCount 5` and manual review. Link and command verification deferred to Phase 11.

**Status:** GENERATED

---

## FILE 002: LICENSE

**Relative path:** `LICENSE`

**Purpose:** MIT license text for the repository and the IPUBID-Syn dataset.

**Dependencies:** None.

**Complete source code:**

```text
MIT License

Copyright (c) 2026 Sanjay Agal

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.