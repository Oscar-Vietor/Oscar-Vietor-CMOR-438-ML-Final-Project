# Student-owned pure-NumPy algorithms

All 16 student-authored estimators in this package are implemented in pure Python and NumPy (zero `scikit-learn` imports) and registered in [`../registry.py`](../registry.py) under `STUDENT_ALGORITHMS`.

## Estimator index

| Module | Estimators | Registry keys |
| :--- | :--- | :--- |
| [`ridge.py`](ridge.py) | `RidgeRegressor` (closed-form SVD Ridge; OLS when `alpha=0.0`) | `"ridge_regression"` |
| [`logistic.py`](logistic.py) | `LogisticClassifier` (damped Newton/IRLS + Armijo line search) | `"logistic_regression"` |
| [`svm.py`](svm.py) | `LinearSVM` (L2-regularized hinge subgradient descent) | `"linear_svm"` |
| [`neighbors.py`](neighbors.py) | `KNNClassifier`, `KNNRegressor` (Euclidean/Manhattan, uniform/distance) | `"knn_classifier"`, `"knn_regressor"` |
| [`trees.py`](trees.py) | `DecisionTreeClassifier` (Gini/entropy), `DecisionTreeRegressor` (MSE) | `"decision_tree_classifier"`, `"decision_tree_regressor"` |
| [`ensembles.py`](ensembles.py) | `RandomForestClassifier`, `RandomForestRegressor`, `GradientBoostingClassifier`, `GradientBoostingRegressor` | `"random_forest_classifier"`, `"random_forest_regressor"`, `"gradient_boosting_classifier"`, `"gradient_boosting_regressor"` |
| [`neural_networks.py`](neural_networks.py) | `MLPClassifier`, `MLPRegressor` (mini-batch momentum SGD + L2) | `"mlp_classifier"`, `"mlp_regressor"` |
| [`decomposition.py`](decomposition.py) | `PCA` (centered thin SVD with deterministic sign flip) | `"pca"` |
| [`clustering.py`](clustering.py) | `KMeans` (`k-means++` + Lloyd), `DBSCAN` (core/border/noise `-1`) | `"kmeans"`, `"dbscan"` |

Shared validation mixins and scikit-learn protocol compatibility (`__sklearn_is_fitted__`, `__sklearn_tags__`) live in [`_base.py`](_base.py).
