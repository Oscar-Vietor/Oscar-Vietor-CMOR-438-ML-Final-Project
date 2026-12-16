# Course package provenance

## Reviewed dependency

- **Template / local package:** `dsm-final-project` (`1.0.5` declared in `pyproject.toml`, module `dsm_project` under `src/dsm_project/`).
- **Upstream course release:** Standalone repository derived from the CMOR 438 / INDE 577 project template.
- **Repository commit at documentation update:** `main` (following completion of Notebooks 01–06, student algorithm suite, and monitoring/drift endpoints).
- **Lockfile revision (`uv.lock` SHA-256):** `205DB6082C333E10149632E31DD02C1A76F9F037742B1FE7B0B94BA2451AB4F1`.
- **Observed Python environment versions (`uv run --no-sync`):** `dsm-final-project 1.0.5`, `pandas 3.1.1`, `scikit-learn 1.9.1`, `numpy 2.5.4`, `fastapi 0.165.0`, `pytest 9.2.0`, `ruff 0.17.6` (Note: `uv.lock` may reflect Dependabot updates; `--no-sync` preserves the current tested environment).

## Shared components used

From the starter `dsm_project` template package:
- **Configuration & data boundaries:** `dsm_project.config` (`ProjectConfig`, `load_config`), `dsm_project.contracts` (`TaskKind`, `TaskDefinition`, `DatasetProvenance`, `ProjectDataset`, `DatasetAdapter`), `dsm_project.data.csv_adapter.CSVProjectAdapter`, `dsm_project.data.registry.load_project_dataset`.
- **Baselines & exemplar estimator:** `dsm_project.algorithms.baselines` (`MeanRegressor`, `MajorityClassifier`), `dsm_project.algorithms.linear.BatchLinearRegressor`, `dsm_project.algorithms.registry` (`STUDENT_ALGORITHMS`, `registered_student_algorithms`, `create_student_algorithm`).
- **Experiment & evaluation wrappers:** `dsm_project.experiments.supervised` (`ExperimentResult`, `available_models`, `fit_supervised_candidate`), `dsm_project.experiments.unsupervised` (`ClusteringResult`, `RepresentationResult`, `run_clustering_example`, `run_pca_example`), `dsm_project.evaluation.comparison.comparison_table`.
- **Packaging, CLI, monitoring, and API boundary:** `dsm_project.artifacts` (`save_bundle`, `load_bundle`), `dsm_project.monitoring.logging.configure_logging`, `dsm_project.service.app.create_app`, `dsm_project.cli` (`main`, `verify`).
- **Separate shared course package dependency:** None required at runtime; `dsm_project` is self-contained and implements the course structural protocols and mathematical contracts directly.

## Local extensions

Project-specific ingestion, standardization, and audit adapters added inside `src/dsm_project/data/`, `scripts/`, and `tests/` rather than an upstream shared course library because they encode source-specific statutory statistical formats and local cache schemas:
- `src/dsm_project/data/bls_lu.py` (+ `scripts/pull_bls_lu.py`, `scripts/build_lu_clean.py`, `data/fixtures/bls_lu_sample/`, `tests/test_bls_lu.py`): BLS CPS `lu` tab-delimited ingestion, lookup joins, and footnotes (`5`, `7`, `11`) preservation.
- `src/dsm_project/data/bibb_dazubi.py` (+ `scripts/pull_bibb_dazubi.py`, `scripts/build_bibb_dazubi_clean.py`, `tests/test_bibb_dazubi.py`): pure-stdlib `.xlsx` XML parsing, KldB 2010 crosswalk joins, multiple-of-3 & `<20` `"*"` auditing, NRW 2024 part-time caution flag.
- `src/dsm_project/data/destatis_21211.py` (+ `scripts/pull_destatis_21211.py`, `scripts/build_destatis_21211_clean.py`, `tests/test_destatis_21211.py`): header-matched streaming `iterparse` extraction across Destatis 2023–2025 `csv-21211-*` workbooks and BStatG § 16 multiple-of-3 audit.
- `src/dsm_project/data/us_apprenticeship.py` (+ `scripts/pull_us_apprenticeship.py`, `scripts/build_us_apprenticeship_clean.py`, `tests/test_us_apprenticeship.py`): DOL ETA annual HTML + `reactable` JSON extraction, state normalization, union sponsorship flag, and `-1` PII sentinel handling.
- **Implemented student extensions:** `src/dsm_project/data/bibb_modeling.py`, `src/dsm_project/data/us_state_panel.py`, `src/dsm_project/algorithms/student/` (`RidgeRegressor`, `LogisticClassifier`, `LinearSVM`, `KNNClassifier`, `KNNRegressor`, `DecisionTreeClassifier`, `DecisionTreeRegressor`, `RandomForestClassifier`, `RandomForestRegressor`, `GradientBoostingClassifier`, `GradientBoostingRegressor`, `MLPClassifier`, `MLPRegressor`, `PCA`, `KMeans`, `DBSCAN`), `src/dsm_project/artifacts/student_bundle.py`, and `src/dsm_project/monitoring/drift.py`.

## Reproducibility statement

In a clean clone of `Oscar-Vietor-CMOR-438-ML-Final-Project` with Python `>=3.12` and `uv`:
```powershell
uv sync --locked --dev
uv run ruff check src tests scripts notebooks
uv run ruff format --check src tests scripts notebooks
uv run pytest tests/test_bls_lu.py tests/test_bibb_dazubi.py tests/test_destatis_21211.py tests/test_us_apprenticeship.py tests/test_us_state_panel.py tests/test_configuration_and_data.py tests/test_repository_contract.py -q
```
To regenerate local raw/finalized datasets (`git`-ignored) and verify SHA-256 digests recorded in each dataset's `provenance.json` and `summary.json`:
```powershell
uv run python scripts/pull_bls_lu.py
uv run python scripts/build_lu_clean.py
uv run python scripts/pull_bibb_dazubi.py
uv run python scripts/build_bibb_dazubi_clean.py
uv run python scripts/build_bibb_modeling_table.py
uv run python scripts/pull_destatis_21211.py
uv run python scripts/build_destatis_21211_clean.py
uv run python scripts/pull_us_apprenticeship.py
uv run python scripts/build_us_apprenticeship_clean.py
```
Full-repository `uv run pytest -q` (including clean-kernel execution of all 17 notebooks in `tests/test_notebooks.py`) is verified after configuring the `dsm-project` Jupyter kernel via `uv run python scripts/setup_project.py`.
