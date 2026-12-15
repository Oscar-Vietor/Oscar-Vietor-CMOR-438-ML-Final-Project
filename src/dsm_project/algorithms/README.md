# Algorithm boundary

This package separates student-authored pure-NumPy ML estimators from reference `scikit-learn` baselines:

- `student/` (`src/dsm_project/algorithms/student/`): **16 pure-NumPy student-authored estimators** (zero `scikit-learn` or external ML library imports) registered explicitly in `STUDENT_ALGORITHMS` (`src/dsm_project/algorithms/registry.py`):
  - **Regression:** `ridge_regression` (`RidgeRegressor`), `decision_tree_regressor` (`DecisionTreeRegressor`), `knn_regressor` (`KNNRegressor`), `random_forest_regressor` (`RandomForestRegressor`), `gradient_boosting_regressor` (`GradientBoostingRegressor`), `mlp_regressor` (`MLPRegressor`).
  - **Classification:** `logistic_regression` (`LogisticClassifier`), `linear_svm` (`LinearSVM`), `decision_tree_classifier` (`DecisionTreeClassifier`), `knn_classifier` (`KNNClassifier`), `random_forest_classifier` (`RandomForestClassifier`), `gradient_boosting_classifier` (`GradientBoostingClassifier`), `mlp_classifier` (`MLPClassifier`).
  - **Unsupervised:** `pca` (`PCA`), `kmeans` (`KMeans`), `dbscan` (`DBSCAN`).
- `baselines.py`: simple `MeanRegressor` and `MajorityClassifier` anchors.
- `linear.py`: transparent `BatchLinearRegressor` template exemplar (`TEMPLATE_ALGORITHMS`).

The `scikit-learn` estimators under `src/dsm_project/experiments/` are trusted references used for differential tests and empirical comparisons—never relabeled as student implementations.

Every student estimator provides:
- a mathematical specification in docstrings and notebooks;
- typed, documented public behavior (`fit`/`predict` and `fit_predict`/`transform`/`predict_proba` where applicable);
- ordinary, boundary, and invalid-input tests (`tests/test_student_*.py` and `tests/test_algorithms.py`);
- analytically checkable cases (closed-form/gradient/residual checks);
- a differential comparison against `scikit-learn` references;
- deterministic randomness via `random_state`;
- explicit numerical/computational limitations; and
- worked case studies across `notebooks/01`–`06`.
