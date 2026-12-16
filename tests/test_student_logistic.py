"""Unit, analytic, failure-mode, and differential tests for LogisticClassifier."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dsm_project.algorithms import (
    LogisticClassifier,
    create_student_algorithm,
    registered_student_algorithms,
)
from dsm_project.algorithms.student import (
    LogisticClassifier as StudentPackageLogistic,
)
from dsm_project.config import load_config
from dsm_project.contracts import ProjectDataset
from dsm_project.data import load_project_dataset
from dsm_project.experiments import evaluate_supervised_estimator


def test_logistic_registry_exports_and_clone() -> None:
    assert "logistic_regression" in registered_student_algorithms()
    estimator = create_student_algorithm("logistic_regression", C=2.5, threshold=0.4)
    assert isinstance(estimator, LogisticClassifier)
    assert LogisticClassifier is StudentPackageLogistic
    assert pytest.approx(2.5) == estimator.C
    assert estimator.threshold == pytest.approx(0.4)

    cloned = clone(estimator)
    assert isinstance(cloned, LogisticClassifier)
    assert pytest.approx(2.5) == cloned.C
    assert cloned.threshold == pytest.approx(0.4)


def test_logistic_analytic_symmetry_gradient_zero_and_monotonicity() -> None:
    features = np.array([[-1.0], [1.0]])
    targets = np.array([0, 1])

    model = LogisticClassifier(C=1.0, tolerance=1e-12).fit(features, targets)
    assert model.converged_ is True
    assert model.intercept_[0] == pytest.approx(0.0, abs=1e-11)
    w = float(model.coef_[0, 0])
    assert w > 0.0

    # At optimum, dJ/dw = -2 / (1 + exp(w)) + w / C == 0.
    grad_at_opt = -2.0 / (1.0 + np.exp(w)) + w
    assert grad_at_opt == pytest.approx(0.0, abs=1e-10)
    assert np.all(np.diff(model.loss_history_) <= 1e-12)

    grid = np.linspace(-3.0, 3.0, 13).reshape(-1, 1)
    logits = model.decision_function(grid)
    probs = model.predict_proba(grid)
    assert probs.shape == (13, 2)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-12)
    assert np.all(np.diff(logits) > 0.0)
    assert np.all(np.diff(probs[:, 1]) > 0.0)


def test_logistic_regularization_threshold_and_string_labels() -> None:
    features = np.array([[-2.0], [-1.0], [-0.2], [0.3], [1.2], [2.2]])
    labels = np.array(["low", "low", "low", "high", "high", "high"])

    strong_reg = LogisticClassifier(C=0.1).fit(features, labels)
    weak_reg = LogisticClassifier(C=10.0).fit(features, labels)
    assert strong_reg.converged_ is True
    assert weak_reg.converged_ is True
    assert abs(strong_reg.coef_[0, 0]) < abs(weak_reg.coef_[0, 0])
    np.testing.assert_array_equal(strong_reg.classes_, ["high", "low"])

    # Verify threshold shifts predicted positive count monotonically on binary 0/1.
    y_bin = np.array([0, 0, 0, 1, 1, 1])
    low_thr = LogisticClassifier(C=1.0, threshold=0.25).fit(features, y_bin)
    mid_thr = LogisticClassifier(C=1.0, threshold=0.50).fit(features, y_bin)
    high_thr = LogisticClassifier(C=1.0, threshold=0.75).fit(features, y_bin)
    test_grid = np.linspace(-1.5, 1.5, 21).reshape(-1, 1)
    assert (
        int(low_thr.predict(test_grid).sum())
        >= int(mid_thr.predict(test_grid).sum())
        >= int(high_thr.predict(test_grid).sum())
    )

    no_bias = LogisticClassifier(C=1.0, fit_intercept=False).fit(features, y_bin)
    assert no_bias.intercept_[0] == 0.0
    assert no_bias.decision_function([[0.0]])[0] == pytest.approx(0.0)
    assert no_bias.predict_proba([[0.0]])[0, 1] == pytest.approx(0.5)


def test_logistic_rejects_invalid_params_targets_shapes_and_unfitted() -> None:
    for bad_c in (0.0, -1.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="C must"):
            LogisticClassifier(C=bad_c)

    for bad_thr in (0.0, 1.0, -0.2, 1.2, float("nan"), True):
        with pytest.raises(ValueError, match="threshold"):
            LogisticClassifier(threshold=bad_thr)

    for bad_iter in (0, -5, True):
        with pytest.raises(ValueError, match="max_iterations"):
            LogisticClassifier(max_iterations=bad_iter)

    for bad_tol in (-1e-4, float("nan"), True):
        with pytest.raises(ValueError, match="tolerance"):
            LogisticClassifier(tolerance=bad_tol)

    with pytest.raises(ValueError, match="fit_intercept"):
        LogisticClassifier(fit_intercept="yes")  # type: ignore[arg-type]

    unfitted = LogisticClassifier()
    for method_name in ("decision_function", "predict_proba", "predict"):
        with pytest.raises(RuntimeError, match="fit must be called"):
            getattr(unfitted, method_name)([[1.0, 2.0]])

    model = LogisticClassifier()
    with pytest.raises(ValueError, match="two-dimensional"):
        model.fit([1.0, 2.0], [0, 1])
    with pytest.raises(ValueError, match="targets must contain"):
        model.fit([[1.0], [2.0]], [0])
    with pytest.raises(ValueError, match="missing"):
        model.fit([[1.0], [2.0]], [0, None])
    with pytest.raises(ValueError, match="exactly 2 classes"):
        model.fit([[1.0], [2.0]], [1, 1])
    with pytest.raises(ValueError, match="exactly 2 classes"):
        model.fit([[1.0], [2.0], [3.0]], [0, 1, 2])
    with pytest.raises(ValueError, match="finite"):
        model.fit([[1.0], [np.nan]], [0, 1])

    fitted = model.fit([[1.0, 2.0], [3.0, 4.0]], [0, 1])
    with pytest.raises(ValueError, match="wrong shape"):
        fitted.predict([[1.0, 2.0, 3.0]])
    with pytest.raises(ValueError, match="finite"):
        fitted.predict_proba([[1.0, np.inf]])
    for bad_thr in (0.0, 1.0, -0.2, 1.5, float("nan"), True):
        fitted.set_params(threshold=bad_thr)
        with pytest.raises(ValueError, match="threshold"):
            fitted.predict([[1.0, 2.0]])


def test_logistic_is_deterministic_and_matches_sklearn_reference() -> None:
    rng = np.random.default_rng(438)
    features = rng.normal(size=(180, 4))
    logits_true = -0.3 + features @ np.array([1.4, -1.1, 0.7, -0.5])
    probs_true = 1.0 / (1.0 + np.exp(-logits_true))
    targets = (rng.uniform(size=180) < probs_true).astype(int)

    student_a = LogisticClassifier(C=2.0, tolerance=1e-10).fit(features, targets)
    student_b = LogisticClassifier(C=2.0, tolerance=1e-10).fit(features, targets)
    np.testing.assert_array_equal(student_a.coef_, student_b.coef_)
    np.testing.assert_array_equal(student_a.intercept_, student_b.intercept_)

    ref = LogisticRegression(C=2.0, tol=1e-10, max_iter=1_000).fit(features, targets)
    np.testing.assert_allclose(student_a.coef_, ref.coef_, atol=1e-6)
    np.testing.assert_allclose(student_a.intercept_, ref.intercept_, atol=1e-6)
    np.testing.assert_allclose(
        student_a.predict_proba(features), ref.predict_proba(features), atol=1e-6
    )
    np.testing.assert_array_equal(student_a.predict(features), ref.predict(features))


def test_logistic_matches_reference_inside_configured_pipeline() -> None:
    config = load_config("configs/example.toml")
    base_dataset = load_project_dataset(config)
    binary_observations = base_dataset.observations.assign(
        cultivar=(base_dataset.observations["cultivar"] == 0).astype(int)
    )
    dataset = ProjectDataset(
        observations=binary_observations,
        identifier=base_dataset.identifier,
        tasks=base_dataset.tasks,
        provenance=base_dataset.provenance,
    )
    dataset.validate()

    student_pipe = make_pipeline(
        StandardScaler(), LogisticClassifier(C=1.0, tolerance=1e-10)
    )
    ref_pipe = make_pipeline(
        StandardScaler(), LogisticRegression(C=1.0, tol=1e-10, max_iter=3_000)
    )

    student_res = evaluate_supervised_estimator(
        dataset,
        config,
        task_name="classification",
        estimator_name="student:logistic_regression",
        estimator=student_pipe,
    )
    ref_res = evaluate_supervised_estimator(
        dataset,
        config,
        task_name="classification",
        estimator_name="reference:logistic_regression",
        estimator=ref_pipe,
    )

    assert student_res.metric_name == "balanced_accuracy"
    assert student_res.metric_value == pytest.approx(ref_res.metric_value, abs=1e-12)
    np.testing.assert_array_equal(student_res.predictions, ref_res.predictions)
