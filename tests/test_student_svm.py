"""Unit, analytic, failure-mode, and differential tests for LinearSVM."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.datasets import make_classification
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from dsm_project.algorithms import (
    LinearSVM,
    create_student_algorithm,
    registered_student_algorithms,
)
from dsm_project.algorithms.student import LinearSVM as StudentLinearSVM


def test_linear_svm_registry_exports_and_clone() -> None:
    assert "linear_svm" in registered_student_algorithms()
    estimator = create_student_algorithm(
        "linear_svm",
        C=2.5,
        learning_rate=0.05,
        max_iter=1500,
    )
    assert isinstance(estimator, LinearSVM)
    assert LinearSVM is StudentLinearSVM
    assert estimator.C == 2.5
    assert estimator.learning_rate == 0.05
    assert estimator.max_iter == 1500

    cloned = clone(estimator)
    assert isinstance(cloned, LinearSVM)
    assert cloned.C == 2.5


def test_linear_svm_separates_analytic_margin_and_decreases_hinge_loss() -> None:
    features = np.array(
        [
            [-3.0, -1.0],
            [-2.0, -2.0],
            [-1.5, -0.5],
            [1.5, 0.5],
            [2.0, 2.0],
            [3.0, 1.0],
        ]
    )
    targets = np.array(["low", "low", "low", "high", "high", "high"])

    svm = LinearSVM(C=10.0, learning_rate=0.2, max_iter=1500).fit(features, targets)
    np.testing.assert_array_equal(svm.predict(features), targets)
    assert svm.score(features, targets) == pytest.approx(1.0)
    assert svm.loss_history_[-1] < svm.loss_history_[0]
    assert svm.support_mask_.shape == (6,)


def test_linear_svm_rejects_invalid_params_set_params_and_unfitted() -> None:
    for bad_c in (0.0, -1.0, float("nan"), True):
        with pytest.raises(ValueError, match="C"):
            LinearSVM(C=bad_c)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="learning_rate"):
        LinearSVM(learning_rate=0.0)
    with pytest.raises(ValueError, match="max_iter"):
        LinearSVM(max_iter=0)
    with pytest.raises(ValueError, match="tol"):
        LinearSVM(tol=-1e-3)
    with pytest.raises(ValueError, match="random_state"):
        LinearSVM(random_state=-1)

    unfitted = LinearSVM()
    with pytest.raises(RuntimeError, match="fit must be called"):
        unfitted.predict([[1.0, 2.0]])
    with pytest.raises(RuntimeError, match="fit must be called"):
        unfitted.decision_function([[1.0, 2.0]])

    model = LinearSVM()
    model.set_params(C=-5.0)
    with pytest.raises(ValueError, match="C"):
        model.fit([[0.0, 0.0], [1.0, 1.0]], [0, 1])

    fitted = LinearSVM().fit([[0.0, 0.0], [1.0, 1.0]], [0, 1])
    with pytest.raises(ValueError, match="Expected 2 features"):
        fitted.decision_function([[1.0]])


def test_linear_svm_agrees_with_sklearn_linear_svc() -> None:
    x, y = make_classification(
        n_samples=120,
        n_features=6,
        n_informative=4,
        n_redundant=1,
        random_state=438,
    )
    student_pipe = make_pipeline(
        StandardScaler(),
        LinearSVM(C=1.0, learning_rate=0.25, max_iter=3000),
    )
    ref_pipe = make_pipeline(
        StandardScaler(),
        LinearSVC(C=1.0, loss="hinge", random_state=438, max_iter=5000),
    )

    student_pipe.fit(x, y)
    ref_pipe.fit(x, y)
    agreement = float(np.mean(student_pipe.predict(x) == ref_pipe.predict(x)))
    assert agreement >= 0.95
