"""Mathematical and failure-mode tests for project-owned algorithms."""

from pathlib import Path

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dsm_project.algorithms import (
    BatchLinearRegressor,
    MajorityClassifier,
    MeanRegressor,
    create_student_algorithm,
    registered_student_algorithms,
)


def test_baselines_learn_only_training_target_summaries() -> None:
    features = [[0.0], [1.0], [2.0]]

    regressor = MeanRegressor().fit(features, [1.0, 4.0, 7.0])
    classifier = MajorityClassifier().fit(features, ["a", "a", "b"])

    np.testing.assert_allclose(regressor.predict([[10.0], [20.0]]), [4.0, 4.0])
    np.testing.assert_array_equal(classifier.predict([[10.0]]), ["a"])


def test_batch_linear_regression_recovers_an_affine_rule() -> None:
    features = np.linspace(-1.0, 1.0, 80).reshape(-1, 1)
    targets = 1.25 + 2.5 * features[:, 0]
    model = BatchLinearRegressor(learning_rate=0.1, tolerance=1e-10).fit(
        features, targets
    )

    np.testing.assert_allclose(model.coef_, [2.5], atol=1e-5)
    assert model.intercept_ == pytest.approx(1.25, abs=1e-5)
    assert model.loss_history_[-1] < model.loss_history_[0]


def test_batch_linear_regression_agrees_with_trusted_solver() -> None:
    rng = np.random.default_rng(438)
    features = rng.normal(size=(120, 3))
    targets = features @ np.array([0.7, -1.2, 2.1]) + 0.4
    transparent = BatchLinearRegressor(learning_rate=0.08).fit(features, targets)
    trusted = LinearRegression().fit(features, targets)

    np.testing.assert_allclose(
        transparent.predict(features), trusted.predict(features), atol=1e-4
    )


def test_estimators_reject_use_before_fit() -> None:
    with pytest.raises(RuntimeError, match="fit must be called"):
        MeanRegressor().predict([[1.0]])


def test_student_registry_exposes_only_explicit_implementations() -> None:
    from dsm_project.algorithms.registry import TEMPLATE_ALGORITHMS
    from dsm_project.algorithms.student import RidgeRegressor

    assert registered_student_algorithms() == (
        "dbscan",
        "decision_tree_classifier",
        "decision_tree_regressor",
        "gradient_boosting_classifier",
        "gradient_boosting_regressor",
        "kmeans",
        "knn_classifier",
        "knn_regressor",
        "linear_svm",
        "logistic_regression",
        "mlp_classifier",
        "mlp_regressor",
        "pca",
        "random_forest_classifier",
        "random_forest_regressor",
        "ridge_regression",
    )
    assert TEMPLATE_ALGORITHMS["batch_linear_regression"] is BatchLinearRegressor
    estimator = create_student_algorithm("ridge_regression", alpha=1.0)
    assert isinstance(estimator, RidgeRegressor)

    with pytest.raises(ValueError, match="Unknown student algorithm"):
        create_student_algorithm("batch_linear_regression")

    with pytest.raises(ValueError, match="Unknown student algorithm"):
        create_student_algorithm("unknown_algorithm")


def test_batch_linear_regressor_composes_with_sklearn_pipeline() -> None:
    features = np.arange(12, dtype=float).reshape(-1, 1)
    targets = 2.0 * features[:, 0] - 1.0
    pipeline = make_pipeline(
        StandardScaler(),
        BatchLinearRegressor(learning_rate=0.05),
    ).fit(features, targets)

    assert pipeline.predict(features).shape == targets.shape
    assert pipeline.get_params()["batchlinearregressor__learning_rate"] == 0.05


def test_student_modules_have_no_sklearn_or_external_ml_imports() -> None:
    student_dir = (
        Path(__file__).resolve().parents[1] / "src/dsm_project/algorithms/student"
    )
    forbidden = ("sklearn", "scipy", "lightgbm", "xgboost", "catboost", "statsmodels")
    for py_file in sorted(student_dir.glob("*.py")):
        source = py_file.read_text(encoding="utf-8")
        for line in source.splitlines():
            stripped = line.strip()
            if stripped.startswith(("import ", "from ")):
                for pkg in forbidden:
                    assert pkg not in stripped, f"{py_file.name}: {stripped}"


def test_student_estimators_reject_invalid_set_params() -> None:
    for name in registered_student_algorithms():
        est = create_student_algorithm(name)
        with pytest.raises(ValueError, match="Invalid parameter"):
            est.set_params(not_a_real_hyperparameter=123)

    x = np.array([[0.0, 1.0], [1.0, 0.0], [2.0, 1.0], [3.0, 0.0]])
    y_reg = np.array([0.0, 1.0, 2.0, 3.0])
    y_cls = np.array([0, 1, 0, 1])

    invalid_cases: dict[str, tuple[dict[str, object], np.ndarray | None]] = {
        "dbscan": ({"eps": "bad"}, None),
        "decision_tree_classifier": ({"min_samples_leaf": 0}, y_cls),
        "decision_tree_regressor": ({"min_samples_split": 1}, y_reg),
        "gradient_boosting_classifier": ({"learning_rate": "bad"}, y_cls),
        "gradient_boosting_regressor": ({"subsample": "bad"}, y_reg),
        "kmeans": ({"n_clusters": 0}, None),
        "knn_classifier": ({"n_neighbors": 0}, y_cls),
        "knn_regressor": ({"weights": "bad"}, y_reg),
        "linear_svm": ({"C": "bad"}, y_cls),
        "logistic_regression": ({"C": 0.0}, y_cls),
        "mlp_classifier": ({"alpha": "bad"}, y_cls),
        "mlp_regressor": ({"tol": "bad"}, y_reg),
        "pca": ({"n_components": 0}, None),
        "random_forest_classifier": ({"n_estimators": 0}, y_cls),
        "random_forest_regressor": ({"max_depth": 0}, y_reg),
        "ridge_regression": ({"alpha": -1.0}, y_reg),
    }
    assert set(invalid_cases) == set(registered_student_algorithms())

    for name, (bad_params, target) in invalid_cases.items():
        est = create_student_algorithm(name).set_params(**bad_params)
        with pytest.raises(ValueError):
            if target is None:
                est.fit(x)
            else:
                est.fit(x, target)
