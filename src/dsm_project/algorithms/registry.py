"""Explicit registry for student-owned algorithm implementations."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from dsm_project.algorithms.linear import BatchLinearRegressor
from dsm_project.algorithms.student import (
    DBSCAN,
    PCA,
    DecisionTreeClassifier,
    DecisionTreeRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    KMeans,
    KNNClassifier,
    KNNRegressor,
    LinearSVM,
    LogisticClassifier,
    MLPClassifier,
    MLPRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
    RidgeRegressor,
)

EstimatorFactory = Callable[..., Any]

# The transparent linear regressor is the template exemplar; keep it separate
# from STUDENT_ALGORITHMS so the student registry contains only pure-NumPy
# student estimators.
TEMPLATE_ALGORITHMS: dict[str, EstimatorFactory] = {
    "batch_linear_regression": BatchLinearRegressor,
}

STUDENT_ALGORITHMS: dict[str, EstimatorFactory] = {
    "dbscan": DBSCAN,
    "decision_tree_classifier": DecisionTreeClassifier,
    "decision_tree_regressor": DecisionTreeRegressor,
    "gradient_boosting_classifier": GradientBoostingClassifier,
    "gradient_boosting_regressor": GradientBoostingRegressor,
    "kmeans": KMeans,
    "knn_classifier": KNNClassifier,
    "knn_regressor": KNNRegressor,
    "linear_svm": LinearSVM,
    "logistic_regression": LogisticClassifier,
    "mlp_classifier": MLPClassifier,
    "mlp_regressor": MLPRegressor,
    "pca": PCA,
    "random_forest_classifier": RandomForestClassifier,
    "random_forest_regressor": RandomForestRegressor,
    "ridge_regression": RidgeRegressor,
}


def registered_student_algorithms() -> tuple[str, ...]:
    """Return stable public names for student-owned implementations."""

    return tuple(sorted(STUDENT_ALGORITHMS))


def create_student_algorithm(name: str, **parameters: Any) -> Any:
    """Construct a registered student estimator.

    Parameters
    ----------
    name
        Stable registry name recorded in configuration and model metadata.
    **parameters
        Explicit constructor parameters for the selected estimator.

    Raises
    ------
    ValueError
        If ``name`` has not been registered as student-owned code.
    """

    try:
        factory = STUDENT_ALGORITHMS[name]
    except KeyError as error:
        choices = ", ".join(registered_student_algorithms())
        message = f"Unknown student algorithm {name!r}; choose from: {choices}"
        raise ValueError(message) from error
    return factory(**parameters)
