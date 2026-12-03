"""Unit, analytic, failure-mode, and differential tests for student RidgeRegressor."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dsm_project.algorithms import (
    RidgeRegressor,
    create_student_algorithm,
    registered_student_algorithms,
)
from dsm_project.algorithms.student import RidgeRegressor as StudentPackageRidge
from dsm_project.config import load_config
from dsm_project.data import load_project_dataset
from dsm_project.experiments import evaluate_supervised_estimator


def test_ridge_registry_and_exports() -> None:
    assert "ridge_regression" in registered_student_algorithms()
    estimator = create_student_algorithm("ridge_regression", alpha=2.5)
    assert isinstance(estimator, RidgeRegressor)
    assert RidgeRegressor is StudentPackageRidge
    assert estimator.alpha == pytest.approx(2.5)
    assert estimator.fit_intercept is True
    cloned = clone(estimator)
    assert isinstance(cloned, RidgeRegressor)
    assert cloned.alpha == pytest.approx(2.5)


def test_ridge_analytic_zero_vs_positive_alpha_hand_calculation() -> None:
    features = np.array([[0.0], [1.0], [2.0], [3.0]])
    targets = np.array([1.0, 3.0, 5.0, 7.0])  # exact y = 1 + 2x

    # Centered x = [-1.5, -0.5, 0.5, 1.5], sum(x_c^2) = 5.0, sum(x_c * y_c) = 10.0.
    ols = RidgeRegressor(alpha=0.0).fit(features, targets)
    np.testing.assert_allclose(ols.coef_, [2.0], atol=1e-12)
    assert ols.intercept_ == pytest.approx(1.0, abs=1e-12)
    assert ols.effective_degrees_of_freedom_ == pytest.approx(1.0, abs=1e-12)
    assert ols.training_objective_ == pytest.approx(0.0, abs=1e-12)

    # For alpha = 5.0: w = 10 / (5 + 5) = 1.0, b = 4.0 - 1.0 * 1.5 = 2.5.
    shrunk = RidgeRegressor(alpha=5.0).fit(features, targets)
    np.testing.assert_allclose(shrunk.coef_, [1.0], atol=1e-12)
    assert shrunk.intercept_ == pytest.approx(2.5, abs=1e-12)
    assert shrunk.effective_degrees_of_freedom_ == pytest.approx(0.5, abs=1e-12)


def test_ridge_shrinkage_monotonicity_and_no_intercept() -> None:
    rng = np.random.default_rng(438)
    features = rng.normal(size=(80, 4))
    targets = 1.5 + features @ np.array([2.0, -1.5, 0.8, -0.4])

    alphas = (0.0, 0.5, 5.0, 50.0)
    norms = []
    dofs = []
    for alpha in alphas:
        model = RidgeRegressor(alpha=alpha).fit(features, targets)
        norms.append(float(np.linalg.norm(model.coef_)))
        dofs.append(model.effective_degrees_of_freedom_)

    assert norms[0] > norms[1] > norms[2] > norms[3]
    assert dofs[0] > dofs[1] > dofs[2] > dofs[3] > 0.0

    no_bias = RidgeRegressor(alpha=1.0, fit_intercept=False).fit(features, targets)
    assert no_bias.intercept_ == 0.0
    np.testing.assert_allclose(no_bias.predict(np.zeros((2, 4))), [0.0, 0.0])


def test_ridge_handles_collinear_simplex_and_single_row() -> None:
    # Mimic compositional schooling shares summing to 100.0 (rank-deficient).
    x1 = np.array([10.0, 20.0, 30.0, 40.0, 50.0, 60.0])
    x2 = np.array([40.0, 20.0, 35.0, 15.0, 30.0, 25.0])
    x3 = 100.0 - x1 - x2
    features = np.column_stack([x1, x2, x3])
    targets = 0.5 * x1 - 0.3 * x2 + 12.0

    # At alpha=0.0, SVD returns finite minimum-norm solution cleanly.
    ols_pinv = RidgeRegressor(alpha=0.0).fit(features, targets)
    assert np.isfinite(ols_pinv.coef_).all()
    np.testing.assert_allclose(ols_pinv.predict(features), targets, atol=1e-10)
    assert ols_pinv.effective_degrees_of_freedom_ == pytest.approx(2.0, abs=1e-9)

    single = RidgeRegressor(alpha=1.0).fit([[1.0, 2.0]], [7.5])
    np.testing.assert_allclose(single.coef_, [0.0, 0.0], atol=1e-12)
    assert single.intercept_ == pytest.approx(7.5)


def test_ridge_rejects_invalid_hyperparameters_shapes_and_unfitted() -> None:
    for bad_alpha in (-0.1, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="alpha"):
            RidgeRegressor(alpha=bad_alpha)

    with pytest.raises(ValueError, match="fit_intercept"):
        RidgeRegressor(fit_intercept="yes")  # type: ignore[arg-type]

    with pytest.raises(RuntimeError, match="fit must be called"):
        RidgeRegressor().predict([[1.0, 2.0]])

    model = RidgeRegressor(alpha=1.0)
    with pytest.raises(ValueError, match="two-dimensional"):
        model.fit([1.0, 2.0], [1.0, 2.0])
    with pytest.raises(ValueError, match="targets"):
        model.fit([[1.0], [2.0]], [1.0])
    with pytest.raises(ValueError, match="finite"):
        model.fit([[1.0], [np.nan]], [1.0, 2.0])
    with pytest.raises(ValueError, match="finite"):
        model.fit([[1.0], [2.0]], [1.0, np.inf])

    fitted = model.fit([[1.0, 2.0], [3.0, 4.0]], [1.0, 2.0])
    with pytest.raises(ValueError, match="wrong shape"):
        fitted.predict([[1.0, 2.0, 3.0]])
    with pytest.raises(ValueError, match="finite"):
        fitted.predict([[1.0, np.nan]])


def test_ridge_is_deterministic_and_matches_sklearn_reference() -> None:
    rng = np.random.default_rng(77)
    base = rng.normal(size=(150, 4))
    # Inject near-collinearity similar to German schooling percentage features.
    collinear = base[:, 0] + 0.01 * rng.normal(size=150)
    features = np.column_stack([base, collinear])
    targets = 3.0 + features @ np.array([1.2, -0.8, 0.5, 2.1, -0.4])

    student_a = RidgeRegressor(alpha=4.0).fit(features, targets)
    student_b = RidgeRegressor(alpha=4.0).fit(features, targets)
    np.testing.assert_array_equal(student_a.coef_, student_b.coef_)
    assert student_a.intercept_ == student_b.intercept_

    sklearn_ridge = Ridge(alpha=4.0, solver="svd").fit(features, targets)
    np.testing.assert_allclose(student_a.coef_, sklearn_ridge.coef_, atol=1e-11)
    assert student_a.intercept_ == pytest.approx(sklearn_ridge.intercept_, abs=1e-11)
    np.testing.assert_allclose(
        student_a.predict(features), sklearn_ridge.predict(features), atol=1e-11
    )

    student_ols = RidgeRegressor(alpha=0.0).fit(features, targets)
    sklearn_ols = LinearRegression().fit(features, targets)
    np.testing.assert_allclose(student_ols.coef_, sklearn_ols.coef_, atol=1e-10)
    assert student_ols.intercept_ == pytest.approx(sklearn_ols.intercept_, abs=1e-10)


def test_ridge_matches_reference_inside_configured_pipeline() -> None:
    config = load_config("configs/example.toml")
    dataset = load_project_dataset(config)

    student_pipe = make_pipeline(StandardScaler(), RidgeRegressor(alpha=5.0))
    ref_pipe = make_pipeline(StandardScaler(), Ridge(alpha=5.0, solver="svd"))

    student_res = evaluate_supervised_estimator(
        dataset,
        config,
        task_name="regression",
        estimator_name="student:ridge_regression",
        estimator=student_pipe,
    )
    ref_res = evaluate_supervised_estimator(
        dataset,
        config,
        task_name="regression",
        estimator_name="reference:ridge",
        estimator=ref_pipe,
    )

    assert student_res.metric_name == "root_mean_squared_error"
    assert student_res.metric_value == pytest.approx(ref_res.metric_value, abs=1e-11)
    np.testing.assert_allclose(student_res.predictions, ref_res.predictions, atol=1e-11)
