# U.S.–Germany Labor Unions & Dual Apprenticeship Analysis

Empirical machine-learning system for Rice University **CMOR 438 / INDE 577** investigating premature contract dissolution, training-occupation stratification, and collective labor representation across **Germany's statutory dual vocational education and training (VET)** system and **United States registered apprenticeships and union affiliation** series.

> **Cross-country non-pooling guardrail:** German statutory BBiG/HwO contract registers (`BIBB DAZUBI`, `Destatis 21211`) and U.S. voluntary/survey series (`BLS CPS lu`, `U.S. DOL RAPIDS/OA`) are analyzed in separate country-specific notebooks and models as complementary institutional lenses. They are **never** concatenated into a single pooled feature matrix or treated as legally equivalent measures.

---

## 1. Scientific & Practical Goals

1. **Predict premature contract dissolution in German dual VET (Supervised Regression & Classification):** Estimate occupation- and state-level contract dissolution rates (`early_termination_rate_lq_pct`, *Lösungsquote*) and elevated-risk tiers (`high_dissolution_risk`) strictly from pre-outcome entrant demographics and prior-schooling composition, evaluated under grouped `occupation_name` holdout splits with zero occupation overlap.
2. **Profile U.S. state unionization and apprenticeship regimes (Unsupervised Learning):** Use `PCA`, `KMeans`, and `DBSCAN` (Notebook 06 density-based outlier screening) to identify recurring state-level institutional profiles across the 50 U.S. states and Washington, D.C. (`FY 2014–2021`, excluding `FY 2012–2013` due to the `active_during_period` vs. `active_end_of_period` metric break).
3. **Test occupational stratification in German dual training (Unsupervised Learning):** Use `PCA` and `KMeans` on strictly pre-outcome entrant shares (`n = 227` occupations) to test Protsch & Solga's (2016) four-tier occupational stratification, holding out realized dissolution rates for post-hoc evaluation only.
4. **Package-first engineering:** All reusable data adapters, cleaning pipelines, student-authored NumPy/Python ML estimators, evaluation utilities, artifact serialization, and FastAPI inference endpoints live in `src/dsm_project/` with `pytest` coverage; notebooks import tested package code and focus on scientific narrative, diagnostics, and visualization.

---

## 2. Installation & Environment Setup

Prerequisites: [Git](https://git-scm.com/), [uv](https://docs.astral.sh/uv/), and Python `>=3.12` (managed automatically by `uv`).

From a fresh clone at the repository root:

```bash
# 1. Install exact locked dependencies into .venv
uv sync --locked

# 2. Verify package imports and install the "DSM Project" (dsm-project) Jupyter kernel
uv run python scripts/setup_project.py

# 3. Verify the end-to-end reference pipeline (data -> model -> evaluation)
uv run dsm-project verify
```

Optional local configuration:

```bash
cp configs/student.toml.example configs/student.toml
```

For building the portable student artifact bundle (`scripts/build_student_artifact.py`), serving the FastAPI prediction & drift API (`scripts/serve_api.py`), and running batch drift checks (`scripts/check_drift.py`), see the operational runbook in [`docs/OPERATIONS.md`](docs/OPERATIONS.md).

To build and run the containerized prediction & drift service locally via Docker Compose:

```bash
docker compose up --build
```

Then open `http://localhost:8000/` for the interactive explorer or verify health via `curl -s http://localhost:8000/health`. Note that the `Dockerfile` builds `artifacts/student-bibb-ridge` from the committed synthetic fixture `data/fixtures/bibb_dazubi_sample.csv` (because `data/local/` is git-ignored), and `GET /health` surfaces `"is_offline_fixture": true` accordingly.

---

## 3. Running Tests & Quality Checks

Run all lint, formatting, and test gates from the repository root using `uv run`:

```bash
# Ruff lint check
uv run ruff check src tests scripts notebooks

# Ruff formatting check
uv run ruff format --check src tests scripts notebooks

# Full test suite (unit, contract, API, and clean-kernel notebook execution)
uv run pytest -q

# Targeted contract, configuration, and smoke checks
uv run pytest tests/test_repository_contract.py tests/test_configuration_and_data.py tests/test_smoke.py -v

# Package build & end-to-end smoke script
uv build
uv run python scripts/smoke_test.py
```

---

## 4. Opening & Executing Notebooks

1. Open the **repository root folder** in VS Code (not an individual `.ipynb` file alone) so relative paths resolve from the project root.
2. Open any notebook under `notebooks/` and select the **`DSM Project`** (`dsm-project`) Jupyter kernel installed by `scripts/setup_project.py`.
3. Run all cells top-to-bottom (**Restart & Run All**), or execute from the command line without modifying tracked cleared-output notebooks (`tests/test_notebooks.py`) or execute an in-place notebook run via `nbclient`:

```bash
# Clean-kernel verification across all 17 notebooks (leaves tracked .ipynb outputs cleared)
uv run pytest tests/test_notebooks.py -v

# Execute a single notebook via nbclient (remember to clear outputs before committing)
uv run jupyter execute --kernel_name=dsm-project --inplace notebooks/01-bibb-dissolution-rate-regression.ipynb
```

**Offline CI & `data/fixtures/` fallback:** Full raw and finalized datasets (`data/raw/`, `data/finalized/`, `data/local/`) are git-ignored. When local finalized tables are absent (such as in a fresh clone or CI), case-study notebooks are designed to fall back automatically to the committed structural fixtures under `data/fixtures/` (`bibb_dazubi_sample.csv`, `us_unions_sample/lu_observations_sample.csv`, `us_apprenticeship_sample/us_apprenticeship_state_panel_sample.csv`) so every notebook executes cleanly from a fresh kernel.

---

## 5. Package & Repository Organization

```text
.
├── .github/workflows/          # CI quality (lint, format, pytest, smoke) & container smoke tests
├── configs/                    # Versioned experiment declarations (student.toml.example, example.toml)
├── data/
│   ├── README.md               # Local vs. committed fixture data boundaries
│   ├── fixtures/               # Committed CI-safe structural samples (BLS, BIBB, DOL)
│   ├── raw/                    # Git-ignored upstream downloads & provenance.json
│   ├── finalized/              # Git-ignored cleaned CSVs, summary.json, & local DATASET_CARD.md
│   └── local/                  # Git-ignored modeling-view tables (e.g. bibb_dazubi_modeling_table.csv)
├── docs/                       # Product contract, dataset card, model card, ADRs, & operations guide
├── examples/                   # Reference course-topic notebooks (read-only template exemplars)
├── notebooks/                  # Student applied case-study notebooks (01–06 completed)
├── scripts/                    # Reproducible pull_*.py, build_*_clean.py, setup_project.py, & smoke_test.py
├── src/dsm_project/
│   ├── algorithms/
│   │   ├── student/            # Student-authored NumPy/Python ML estimators
│   │   ├── registry.py         # Explicit STUDENT_ALGORITHMS registry
│   │   ├── baselines.py        # MeanRegressor & MajorityClassifier baselines
│   │   └── linear.py           # Transparent BatchLinearRegressor exemplar
│   ├── data/                   # Ingestion, cleaning, status flagging, & modeling-view builders
│   ├── experiments/            # Repeatable supervised & unsupervised experiment runners
│   ├── evaluation/             # Metrics, bootstrap CIs, & sklearn differential comparisons
│   ├── artifacts/              # Versioned model bundle save/load contract
│   ├── service/                # FastAPI inference API (GET /health, /model, POST /predict, /monitoring/drift) & UI
│   └── monitoring/             # Structured JSON logging & feature drift detection (drift.py)
└── tests/                      # Unit, analytic, differential, contract, API, & notebook execution tests
```

---

## 6. Complete 11-Algorithm-to-Notebook Mapping

All student-authored estimators live in `src/dsm_project/algorithms/student/` (zero `scikit-learn` imports in student implementations) and are registered in `STUDENT_ALGORITHMS` (`src/dsm_project/algorithms/registry.py`).

| # | Required Course Family | Student Class & Module | Registry Key | Case-Study Notebook(s) & Status |
| --- | --- | --- | --- | --- |
| 1 | **Linear regression (`OLS when alpha=0.0`)** | `RidgeRegressor` (`student/ridge.py`) | `"ridge_regression"` | `notebooks/01-bibb-dissolution-rate-regression.ipynb` (Implemented, PR `#20` / `#28`) |
| 2 | **Logistic regression** | `LogisticClassifier` (`student/logistic.py`) | `"logistic_regression"` | `notebooks/02-bibb-dissolution-risk-classification.ipynb` (Implemented, PR `#21` / `#31`) |
| 3 | **Neural network** | `MLPClassifier` / `MLPRegressor` (`student/neural_networks.py`) | `"mlp_classifier"` / `"mlp_regressor"` | `notebooks/05-bibb-nonlinear-and-ensemble-models.ipynb` (Implemented) |
| 4 | **K-nearest neighbors** | `KNNClassifier` / `KNNRegressor` (`student/neighbors.py`) | `"knn_classifier"` / `"knn_regressor"` | `notebooks/05-bibb-nonlinear-and-ensemble-models.ipynb` (Implemented) |
| 5 | **Classification and regression trees** | `DecisionTreeClassifier` / `DecisionTreeRegressor` (`student/trees.py`) | `"decision_tree_classifier"` / `"decision_tree_regressor"` | `notebooks/02-bibb-dissolution-risk-classification.ipynb` & `notebooks/05-bibb-nonlinear-and-ensemble-models.ipynb` (Implemented) |
| 6 | **Random forests** | `RandomForestClassifier` / `RandomForestRegressor` (`student/ensembles.py`) | `"random_forest_classifier"` / `"random_forest_regressor"` | `notebooks/05-bibb-nonlinear-and-ensemble-models.ipynb` (Implemented) |
| 7 | **Additional ensemble method** | `GradientBoostingClassifier` / `GradientBoostingRegressor` (`student/ensembles.py`) | `"gradient_boosting_classifier"` / `"gradient_boosting_regressor"` | `notebooks/05-bibb-nonlinear-and-ensemble-models.ipynb` (Implemented) |
| 8 | **PCA** | `PCA` (`student/decomposition.py`) | `"pca"` | `notebooks/03-us-union-apprenticeship-clustering.ipynb` & `notebooks/04-bibb-occupation-tier-clustering.ipynb` (Implemented) |
| 9 | **K-means clustering** | `KMeans` (`student/clustering.py`) | `"kmeans"` | `notebooks/03-us-union-apprenticeship-clustering.ipynb` & `notebooks/04-bibb-occupation-tier-clustering.ipynb` (Implemented) |
| 10 | **DBSCAN** | `DBSCAN` (`student/clustering.py`) | `"dbscan"` | `notebooks/06-us-density-clustering-dbscan.ipynb` (Implemented) |
| 11 | **Linear SVM** | `LinearSVM` (`student/svm.py`) | `"linear_svm"` | `notebooks/05-bibb-nonlinear-and-ensemble-models.ipynb` (Implemented & compared against `sklearn.svm.LinearSVC`) |

---

## 7. Data Sources, Licenses & Download Instructions

Raw and finalized data files are stored locally under `data/raw/`, `data/finalized/`, and `data/local/` (all git-ignored). Committed structural samples for CI live in `data/fixtures/`. Full provenance and SHA-256 checksums are documented in [`docs/DATASET_CARD.md`](docs/DATASET_CARD.md).

| Dataset Key | Source & Portal | License / Terms | Reproducible Pull & Build Commands |
| --- | --- | --- | --- |
| `de_bibb_dazubi` | Bundesinstitut für Berufsbildung (BIBB) DAZUBI (`https://www.bibb.de/de/12129.php`) | **CC BY-SA 4.0** | `uv run python scripts/pull_bibb_dazubi.py` -> `uv run python scripts/build_bibb_dazubi_clean.py` -> `uv run python scripts/build_bibb_modeling_table.py` |
| `de_destatis_21211` | Statistisches Bundesamt (Destatis) EVAS `21211` (`destatis.de`) | Destatis public attribution (`© Statistisches Bundesamt, 2026`) | `uv run python scripts/pull_destatis_21211.py` -> `uv run python scripts/build_destatis_21211_clean.py` |
| `us_unions` | U.S. BLS Current Population Survey `lu.*` (`https://download.bls.gov/pub/time.series/lu/`) | Public U.S. federal statistical flat files | `uv run python scripts/pull_bls_lu.py` -> `uv run python scripts/build_lu_clean.py` |
| `us_apprenticeship` | U.S. DOL ETA (`dol.gov/.../statistics/2011..2021`) & `apprenticeship.gov` Grantee Report | Public U.S. federal public-domain releases | `uv run python scripts/pull_us_apprenticeship.py` -> `uv run python scripts/build_us_apprenticeship_clean.py` |

---

## 8. Known Limitations & Responsible-Use Boundaries

- **Upstream disclosure & small-cell suppression:** BIBB suppresses rates with `< 20` base contracts (`"*"`), BLS `lu` suppresses cells with `"-"` (`footnote_codes == "7"`), and U.S. DOL Grantee JSON encodes PII suppression as `-1`. All pipelines preserve raw tokens and explicit `*_status` flags without silent zero-imputation; complete-case modeling underrepresents small states (e.g., Bremen, Saarland) and niche trades.
- **Confidentiality rounding noise:** Destatis `21211` and BIBB DAZUBI round contract counts to multiples of 3 under § 16 BStatG, introducing up to `±1` cell noise that can jitter derived percentages near classification thresholds.
- **Metric & reporting breaks:** U.S. DOL state tables in `FY 2012–2013` measure `active_during_period` rather than year-end `active_end_of_period` stock (`FY 2014–2021`), so U.S. state clustering restricts strictly to `FY 2014–2021`. BIBB `2024` NRW MFA/ZFA part-time counts contain an upstream over-reporting anomaly (`nrw_part_time_2024_caution`).
- **Compositional collinearity & ecological fallacy:** Prior-schooling shares (`no_lower_sec`, `lower_sec`, `intermediate_sec`, `upper_sec`) sum near 100%, requiring regularization (`RidgeRegressor`) or orthogonalization (`PCA`). Macro state/occupation models must **never** be used for individual hiring, apprentice selection, termination, or causal claims about individual behavior.
