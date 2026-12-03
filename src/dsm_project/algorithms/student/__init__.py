"""Student-owned algorithm implementations.

Add course algorithms here, then expose them through
``dsm_project.algorithms.registry.STUDENT_ALGORITHMS``.
"""

from dsm_project.algorithms.student.clustering import KMeans
from dsm_project.algorithms.student.decomposition import PCA
from dsm_project.algorithms.student.ensembles import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from dsm_project.algorithms.student.logistic import LogisticClassifier
from dsm_project.algorithms.student.neighbors import KNNClassifier, KNNRegressor
from dsm_project.algorithms.student.ridge import RidgeRegressor
from dsm_project.algorithms.student.trees import (
    DecisionTreeClassifier,
    DecisionTreeRegressor,
)

__all__ = [
    "DecisionTreeClassifier",
    "DecisionTreeRegressor",
    "GradientBoostingClassifier",
    "GradientBoostingRegressor",
    "KMeans",
    "KNNClassifier",
    "KNNRegressor",
    "LogisticClassifier",
    "PCA",
    "RandomForestClassifier",
    "RandomForestRegressor",
    "RidgeRegressor",
]
