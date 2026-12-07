# Student project case studies

This directory contains the six primary case-study notebooks (`01`–`06`), alongside the starter template (`00-guided-case-study-template.ipynb`) and course-topic reference examples under `examples/`. All notebooks follow [`docs/NOTEBOOK_CASE_STUDY_STANDARD.md`](../docs/NOTEBOOK_CASE_STUDY_STANDARD.md).

## Case-study index

| Notebook | Title | Paradigm | Dataset | Algorithms covered |
| :--- | :--- | :--- | :--- | :--- |
| [01-bibb-dissolution-rate-regression.ipynb](01-bibb-dissolution-rate-regression.ipynb) | German Dual-Apprenticeship Early Contract Dissolution Rate | Supervised Regression | BIBB DAZUBI 2025 (`data/local/bibb_dazubi_modeling_table.csv`) | `MeanRegressor`, `RidgeRegressor` |
| [02-bibb-dissolution-risk-classification.ipynb](02-bibb-dissolution-risk-classification.ipynb) | High-Dissolution-Risk Apprenticeship Cohorts | Supervised Classification | BIBB DAZUBI 2025 (`data/local/bibb_dazubi_modeling_table.csv`) | `MajorityClassifier`, `LogisticClassifier`, `DecisionTreeClassifier` |
| [03-us-union-apprenticeship-clustering.ipynb](03-us-union-apprenticeship-clustering.ipynb) | U.S. State Union Density, Wages & Apprenticeship Structure | Unsupervised (PCA + Clustering) | U.S. BLS `lu` + DOL ETA Registered Apprenticeship | `PCA`, `KMeans` |
| [04-bibb-occupation-tier-clustering.ipynb](04-bibb-occupation-tier-clustering.ipynb) | Occupational Tiers in German Dual Vocational Training | Unsupervised (PCA + Clustering) | BIBB DAZUBI 2025 (`data/local/bibb_dazubi_modeling_table.csv`) | `PCA`, `KMeans` |
| [05-bibb-nonlinear-and-ensemble-models.ipynb](05-bibb-nonlinear-and-ensemble-models.ipynb) | Nonlinear & Ensemble Generalization on BIBB Dissolution | Supervised Regression & Classification | BIBB DAZUBI 2025 (`data/local/bibb_dazubi_modeling_table.csv`) | `KNNRegressor`, `KNNClassifier`, `DecisionTreeRegressor`, `DecisionTreeClassifier`, `RandomForestRegressor`, `RandomForestClassifier`, `GradientBoostingRegressor`, `GradientBoostingClassifier`, `MLPRegressor`, `MLPClassifier`, `LinearSVM` |
| [06-us-density-clustering-dbscan.ipynb](06-us-density-clustering-dbscan.ipynb) | Density-Based State Profiling & Outlier Detection | Unsupervised (Density Clustering) | U.S. BLS `lu` + DOL ETA Registered Apprenticeship | `DBSCAN`, `KMeans` |

## Reproducibility & cleared outputs

- **Cleared outputs:** Committed `.ipynb` files intentionally store cleared cell outputs (`outputs: []`, `execution_count: null`) per `NOTEBOOK_CASE_STUDY_STANDARD.md`.
- **Offline fixture fallback:** When `data/local/` datasets are absent (e.g., in a fresh clone or CI runner), notebooks automatically fall back to committed synthetic/sample fixtures under `data/fixtures/` so every notebook executes cleanly end-to-end.
