# Contributing to IPUBID-Syn

## Scope

Contributions are accepted for bug fixes, reproducibility improvements, additional
baselines, documentation, and test coverage. Changes that alter the synthetic
data-generating mechanisms or the experimental protocol require a corresponding update to
`docs/dataset_documentation.md` or `docs/experimental_protocol.md`.

## Scientific integrity rules

1. Never hardcode, estimate, or fabricate performance metrics, p-values, confidence
   intervals, or figure values. Every numeric result must originate from executed code.
2. Report negative and inconclusive results. Do not suppress failed experiments.
3. Synthetic findings must be labelled as simulated in all documentation and outputs.
4. Do not introduce target, duplicate, temporal, or university-identity leakage. Run
   `pytest tests/test_no_leakage.py` before opening a pull request.
5. Do not commit generated datasets, trained models, or result artifacts. They are
   git-ignored by design.

## Architecture rules

1. One module per file. Do not combine multiple Python modules in a single file.
2. Dependencies point downward only, per the layer map in `PROJECT_FILE_MANIFEST.md`.
3. `evaluation/` must not import `models/`; accept arrays and estimators via duck typing.
4. `visualization/` must not import `experiments/`; read result artifacts from `results/`.
5. Optional dependencies (graph, temporal) must remain isolated and must never be required
   for the core pipeline to execute.
6. All random sampling must use the `SeedSequence` factory in `src/utils/seed_utils.py`.
   Global seeding is prohibited.
7. All file I/O must specify `encoding="utf-8"`.

## Coding standards

- Python 3.12, type hints on public functions, docstrings on public modules and classes.
- `ruff` for linting and formatting: `ruff check .` and `ruff format --check .`
- `mypy` for static checks on `src/`: `mypy src`
- Line length 100.

## Development workflow

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
pip install -e .
pytest -q