"""Project-owned algorithms and explicit trusted-library adapters."""

from dsm_project.algorithms.baselines import MajorityClassifier, MeanRegressor
from dsm_project.algorithms.linear import BatchLinearRegressor
from dsm_project.algorithms.registry import (
    STUDENT_ALGORITHMS,
    create_student_algorithm,
    registered_student_algorithms,
)
from dsm_project.algorithms.student import (
    PCA,
    DecisionTreeClassifier,
    KMeans,
    LogisticClassifier,
    RidgeRegressor,
)

__all__ = [
    "STUDENT_ALGORITHMS",
    "BatchLinearRegressor",
    "DecisionTreeClassifier",
    "KMeans",
    "LogisticClassifier",
    "MajorityClassifier",
    "MeanRegressor",
    "PCA",
    "RidgeRegressor",
    "create_student_algorithm",
    "registered_student_algorithms",
]
