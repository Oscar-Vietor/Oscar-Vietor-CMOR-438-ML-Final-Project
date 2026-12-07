"""Student-owned algorithm implementations.

Add course algorithms here, then expose them through
``dsm_project.algorithms.registry.STUDENT_ALGORITHMS``.
"""

from dsm_project.algorithms.student.clustering import DBSCAN, KMeans
from dsm_project.algorithms.student.decomposition import PCA
from dsm_project.algorithms.student.ensembles import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from dsm_project.algorithms.student.logistic import LogisticClassifier
from dsm_project.algorithms.student.neighbors import KNNClassifier, KNNRegressor
from dsm_project.algorithms.student.neural_networks import MLPClassifier, MLPRegressor
from dsm_project.algorithms.student.ridge import RidgeRegressor
from dsm_project.algorithms.student.svm import LinearSVM
from dsm_project.algorithms.student.trees import (
    DecisionTreeClassifier,
    DecisionTreeRegressor,
)

__all__ = [
    "DBSCAN",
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
    "PCA",
    "RandomForestClassifier",
    "RandomForestRegressor",
    "RidgeRegressor",
]
