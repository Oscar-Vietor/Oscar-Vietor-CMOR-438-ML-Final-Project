"""Student-owned algorithm implementations.

Add course algorithms here, then expose them through
``dsm_project.algorithms.registry.STUDENT_ALGORITHMS``.
"""

from dsm_project.algorithms.student.logistic import LogisticClassifier
from dsm_project.algorithms.student.ridge import RidgeRegressor

__all__ = ["LogisticClassifier", "RidgeRegressor"]
