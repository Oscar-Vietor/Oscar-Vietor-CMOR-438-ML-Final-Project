"""Project-owned algorithms and explicit trusted-library adapters."""

from dsm_project.algorithms.baselines import MajorityClassifier, MeanRegressor
from dsm_project.algorithms.linear import BatchLinearRegressor
from dsm_project.algorithms.registry import (
    STUDENT_ALGORITHMS,
    create_student_algorithm,
    registered_student_algorithms,
)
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

__all__ = [
    "DBSCAN",
    "STUDENT_ALGORITHMS",
    "BatchLinearRegressor",
    "DecisionTreeClassifier",
    "DecisionTreeRegressor",
    "GradientBoostingClassifier",
    "GradientBoostingRegressor",
    "KMeans",
    "KNNClassifier",
    "KNNRegressor",
    "LinearSVM",
    "LogisticClassifier",
    "MLPClassifier",
    "MLPRegressor",
    "MajorityClassifier",
    "MeanRegressor",
    "PCA",
    "RandomForestClassifier",
    "RandomForestRegressor",
    "RidgeRegressor",
    "create_student_algorithm",
    "registered_student_algorithms",
]
