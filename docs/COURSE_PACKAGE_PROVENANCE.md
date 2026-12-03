# Course package provenance

## Reviewed dependency

- **Template / local package:** `dsm-final-project` (`0.1.0` declared in `pyproject.toml`, module `dsm_project` under `src/dsm_project/`).
- **Upstream course release tag:** `TO BE VERIFIED` (the local `git log` begins directly with repository commits rather than preserving an upstream course-template remote/tag; `../course-materials` is present locally as a read-only reference directory).
- **Repository commit at documentation update:** `0b43ed409f29f829e09408b2675828c571e200e5` (`team/us-apprenticeship`, prior to uncommitted `docs/` updates).
- **Lockfile revision (`uv.lock` SHA-256):** `06F87F850838BE99443916EC5933F08C41D1D7BF5748DCF64032A305D6C81570`.
- **Observed Python environment versions (`uv run --no-sync`):** `dsm-final-project 0.1.0`, `pandas 3.1.0`, `scikit-learn 1.9.1`, `numpy 2.5.4`, `fastapi 0.161.1`, `pytest 9.1.1`, `ruff 0.17.2` (Note: `uv.lock` may reflect Dependabot updates; `--no-sync` preserves the current tested environment).

## Shared components used

From the starter `dsm_project` template package:
- **Configuration & data boundaries:** `dsm_project.config` (`ProjectConfig`, `load_config`), `dsm_project.contracts` (`TaskKind`, `TaskDefinition`, `DatasetProvenance`, `ProjectDataset`, `DatasetAdapter`), `dsm_project.data.csv_adapter.CSVProjectAdapter`, `dsm_project.data.registry.load_project_dataset`.
- **Baselines & exemplar estimator:** `dsm_project.algorithms.baselines` (`MeanRegressor`, `MajorityClassifier`), `dsm_project.algorithms.linear.BatchLinearRegressor`, `dsm_project.algorithms.registry` (`STUDENT_ALGORITHMS`, `registered_student_algorithms`, `create_student_algorithm`).
- **Experiment & evaluation wrappers:** `dsm_project.experiments.supervised` (`ExperimentResult`, `available_models`, `fit_supervised_candidate`), `dsm_project.experiments.unsupervised` (`ClusteringResult`, `RepresentationResult`, `run_clustering_example`, `run_pca_example`), `dsm_project.evaluation.comparison.comparison_table`.
- **Packaging, CLI, monitoring, and API boundary:** `dsm_project.artifacts` (`save_bundle`, `load_bundle`), `dsm_project.monitoring.logging.configure_logging`, `dsm_project.service.app.create_app`, `dsm_project.cli` (`main`, `verify`).
- **Separate shared course package dependency (if distributed externally outside this template repo):** `TO BE VERIFIED` (verify against `../course-materials` syllabus/lockfile if an external course package exists beyond the templated `src/dsm_project/` modules).

## Local extensions

Project-specific ingestion, standardization, and audit adapters added inside `src/dsm_project/data/`, `scripts/`, and `tests/` rather than an upstream shared course library because they encode source-specific statutory statistical formats and local cache schemas:
- `src/dsm_project/data/bls_lu.py` (+ `scripts/pull_bls_lu.py`, `scripts/build_lu_clean.py`, `data/fixtures/bls_lu_sample/`, `tests/test_bls_lu.py`): BLS CPS `lu` tab-delimited ingestion, lookup joins, and footnotes (`5`, `7`, `11`) preservation.
- `src/dsm_project/data/bibb_dazubi.py` (+ `scripts/pull_bibb_dazubi.py`, `scripts/build_bibb_dazubi_clean.py`, `tests/test_bibb_dazubi.py`): pure-stdlib `.xlsx` XML parsing, KldB 2010 crosswalk joins, multiple-of-3 & `<20` `"*"` auditing, NRW 2024 part-time caution flag.
- `src/dsm_project/data/destatis_21211.py` (+ `scripts/pull_destatis_21211.py`, `scripts/build_destatis_21211_clean.py`, `tests/test_destatis_21211.py`): header-matched streaming `iterparse` extraction across Destatis 2023–2025 `csv-21211-*` workbooks and BStatG § 16 multiple-of-3 audit.
- `src/dsm_project/data/us_apprenticeship.py` (+ `scripts/pull_us_apprenticeship.py`, `scripts/build_us_apprenticeship_clean.py`, `tests/test_us_apprenticeship.py`): DOL ETA annual HTML + `reactable` JSON extraction, state normalization, union sponsorship flag, and `-1` PII sentinel handling.
- Planned project extensions (`TO BE VERIFIED`): task-specific modeling-view builder(s) and custom student-owned algorithms under `src/dsm_project/algorithms/student/`.

## Reproducibility statement

In a clean clone of `Oscar-Vietor-CMOR-438-ML-Final-Project` with Python `>=3.12` and `uv`:
```powershell
uv sync --locked --dev
uv run ruff check src tests scripts
uv run pytest tests/test_bls_lu.py tests/test_bibb_dazubi.py tests/test_destatis_21211.py tests/test_us_apprenticeship.py tests/test_configuration_and_data.py tests/test_repository_contract.py -q
```
To regenerate local raw/finalized datasets (`git`-ignored) and verify SHA-256 digests recorded in each dataset's `provenance.json` and `summary.json`:
```powershell
uv run python scripts/pull_bls_lu.py
uv run python scripts/build_lu_clean.py
uv run python scripts/pull_bibb_dazubi.py
uv run python scripts/build_bibb_dazubi_clean.py
uv run python scripts/pull_destatis_21211.py
uv run python scripts/build_destatis_21211_clean.py
uv run python scripts/pull_us_apprenticeship.py
uv run python scripts/build_us_apprenticeship_clean.py
```
`TO BE VERIFIED`: Full-repository `pytest -q` notebook execution (`tests/test_notebooks.py`) requires configuring the `dsm-project` Jupyter kernel (`uv run python scripts/setup_project.py`) and verifying runtime teardown under Windows.
