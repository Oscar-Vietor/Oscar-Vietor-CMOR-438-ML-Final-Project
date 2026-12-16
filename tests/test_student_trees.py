"""Unit, analytic, failure-mode, and differential tests for DecisionTreeClassifier."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import (
    DecisionTreeClassifier as SklearnDecisionTreeClassifier,
)
from sklearn.tree import (
    DecisionTreeRegressor as SklearnDecisionTreeRegressor,
)

from dsm_project.algorithms import (
    DecisionTreeClassifier,
    DecisionTreeRegressor,
    create_student_algorithm,
    registered_student_algorithms,
)
from dsm_project.algorithms.student import (
    DecisionTreeClassifier as StudentPackageTree,
)
from dsm_project.config import load_config
from dsm_project.data import load_project_dataset
from dsm_project.experiments import evaluate_supervised_estimator


def test_tree_registry_exports_and_clone() -> None:
    assert "decision_tree_classifier" in registered_student_algorithms()
    estimator = create_student_algorithm(
        "decision_tree_classifier",
        criterion="entropy",
        max_depth=3,
        min_samples_leaf=2,
    )
    assert isinstance(estimator, DecisionTreeClassifier)
    assert DecisionTreeClassifier is StudentPackageTree
    assert estimator.criterion == "entropy"
    assert estimator.max_depth == 3
    assert estimator.min_samples_leaf == 2

    cloned = clone(estimator)
    assert isinstance(cloned, DecisionTreeClassifier)
    assert cloned.criterion == "entropy"
    assert cloned.max_depth == 3
    assert cloned.min_samples_leaf == 2


def test_tree_hand_computable_threshold_and_step_function() -> None:
    # Exact 1D step function: y=0 for x <= 2.5, y=1 for x >= 3.5 -> midpoint 3.0.
    features = np.array([[1.0], [2.0], [2.5], [3.5], [4.0], [5.0]])
    targets = np.array([0, 0, 0, 1, 1, 1])

    stump = DecisionTreeClassifier(max_depth=1).fit(features, targets)
    assert stump.get_depth() == 1
    assert stump.get_n_leaves() == 2
    assert stump.tree_.threshold == pytest.approx(3.0)
    assert stump.tree_.impurity == pytest.approx(0.5)
    np.testing.assert_allclose(stump.feature_importances_, [1.0])
    np.testing.assert_array_equal(stump.predict([[2.9], [3.0], [3.1]]), [0, 0, 1])
    np.testing.assert_allclose(
        stump.predict_proba([[2.9], [3.1]]),
        [[1.0, 0.0], [0.0, 1.0]],
    )


def test_tree_depth_leaf_and_impurity_stopping_regularization() -> None:
    # Two-stage axis-aligned interaction requires depth 2 to separate cleanly.
    features = np.array(
        [
            [-2.0, -1.0],
            [-1.0, 2.0],
            [-1.5, 0.5],
            [1.0, -2.0],
            [2.0, -1.0],
            [1.5, -1.5],
            [1.0, 1.0],
            [2.0, 2.0],
            [1.5, 1.5],
        ]
    )
    targets = np.array(
        ["low", "low", "low", "mid", "mid", "mid", "high", "high", "high"]
    )

    depth2 = DecisionTreeClassifier(max_depth=2, criterion="entropy").fit(
        features, targets
    )
    assert depth2.get_depth() == 2
    assert depth2.get_n_leaves() == 3
    np.testing.assert_array_equal(depth2.predict(features), targets)

    # min_samples_leaf=4 restricts depth <= 1 and <= 2 leaves (9 samples < 4*2*2).
    leaf_reg = DecisionTreeClassifier(max_depth=4, min_samples_leaf=4).fit(
        features, targets
    )
    assert leaf_reg.get_depth() <= 1
    assert leaf_reg.get_n_leaves() <= 2

    # High min_impurity_decrease prevents any split -> single root leaf.
    pruned = DecisionTreeClassifier(max_depth=4, min_impurity_decrease=1.2).fit(
        features, targets
    )
    assert pruned.get_depth() == 0
    assert pruned.get_n_leaves() == 1
    np.testing.assert_allclose(pruned.feature_importances_, [0.0, 0.0])

    # Single-class target builds a clean depth-0 root leaf.
    single_cls = DecisionTreeClassifier(max_depth=3).fit(
        features[:3], np.array(["only", "only", "only"])
    )
    assert single_cls.get_depth() == 0
    assert single_cls.get_n_leaves() == 1
    np.testing.assert_array_equal(single_cls.predict(features[:2]), ["only", "only"])

    # max_depth=0 builds a root-only stump for both classifier and regressor.
    stump_cls = DecisionTreeClassifier(max_depth=0).fit(features, targets)
    assert stump_cls.get_depth() == 0
    assert stump_cls.get_n_leaves() == 1
    stump_reg = DecisionTreeRegressor(max_depth=0).fit(
        features, np.arange(len(features), dtype=float)
    )
    assert stump_reg.max_depth_ == 0
    assert stump_reg.n_leaves_ == 1


def test_tree_rejects_invalid_hyperparameters_shapes_and_unfitted() -> None:
    with pytest.raises(ValueError, match="criterion"):
        DecisionTreeClassifier(criterion="log_loss")  # type: ignore[arg-type]
    for bad_depth in (-1, -2, True, 1.5):
        with pytest.raises(ValueError, match="max_depth"):
            DecisionTreeClassifier(max_depth=bad_depth)  # type: ignore[arg-type]
    for bad_split in (1, 0, True):
        with pytest.raises(ValueError, match="min_samples_split"):
            DecisionTreeClassifier(min_samples_split=bad_split)
    for bad_leaf in (0, -1, True):
        with pytest.raises(ValueError, match="min_samples_leaf"):
            DecisionTreeClassifier(min_samples_leaf=bad_leaf)
    for bad_dec in (-0.1, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="min_impurity_decrease"):
            DecisionTreeClassifier(min_impurity_decrease=bad_dec)

    unfitted = DecisionTreeClassifier()
    for method in ("predict", "predict_proba", "get_depth", "get_n_leaves"):
        with pytest.raises(RuntimeError, match="fit must be called"):
            if method in ("get_depth", "get_n_leaves"):
                getattr(unfitted, method)()
            else:
                getattr(unfitted, method)([[1.0, 2.0]])

    model = DecisionTreeClassifier()
    with pytest.raises(ValueError, match="two-dimensional"):
        model.fit([1.0, 2.0], [0, 1])
    with pytest.raises(ValueError, match="targets must contain"):
        model.fit([[1.0], [2.0]], [0])
    with pytest.raises(ValueError, match="missing"):
        model.fit([[1.0], [2.0]], [0, None])
    with pytest.raises(ValueError, match="finite"):
        model.fit([[1.0], [np.nan]], [0, 1])

    fitted = model.fit([[1.0, 2.0], [3.0, 4.0]], [0, 1])
    with pytest.raises(ValueError, match="wrong shape"):
        fitted.predict([[1.0, 2.0, 3.0]])
    with pytest.raises(ValueError, match="finite"):
        fitted.predict_proba([[1.0, np.inf]])


def test_tree_is_deterministic_and_matches_sklearn_reference() -> None:
    rng = np.random.default_rng(438)
    features = rng.normal(size=(180, 4))
    targets = np.where(
        features[:, 0] > 0.3,
        np.where(features[:, 1] > 0.0, 2, 1),
        0,
    )

    tree_a = DecisionTreeClassifier(max_depth=3, criterion="gini").fit(
        features, targets
    )
    tree_b = DecisionTreeClassifier(max_depth=3, criterion="gini").fit(
        features, targets
    )
    np.testing.assert_array_equal(tree_a.predict(features), tree_b.predict(features))
    np.testing.assert_allclose(tree_a.feature_importances_, tree_b.feature_importances_)

    ref = SklearnDecisionTreeClassifier(
        max_depth=3, criterion="gini", random_state=438
    ).fit(features, targets)
    np.testing.assert_allclose(
        tree_a.predict_proba(features), ref.predict_proba(features), atol=1e-12
    )
    np.testing.assert_array_equal(tree_a.predict(features), ref.predict(features))
    np.testing.assert_allclose(
        tree_a.feature_importances_, ref.feature_importances_, atol=1e-12
    )

    ent_student = DecisionTreeClassifier(max_depth=3, criterion="entropy").fit(
        features, targets
    )
    ent_ref = SklearnDecisionTreeClassifier(
        max_depth=3, criterion="entropy", random_state=438
    ).fit(features, targets)
    np.testing.assert_allclose(
        ent_student.predict_proba(features), ent_ref.predict_proba(features), atol=1e-12
    )
    np.testing.assert_array_equal(
        ent_student.predict(features), ent_ref.predict(features)
    )
    np.testing.assert_allclose(
        ent_student.feature_importances_, ent_ref.feature_importances_, atol=1e-12
    )


def test_tree_matches_reference_inside_configured_pipeline() -> None:
    config = load_config("configs/example.toml")
    dataset = load_project_dataset(config)

    student_pipe = make_pipeline(
        StandardScaler(),
        DecisionTreeClassifier(max_depth=4, criterion="gini"),
    )
    ref_pipe = make_pipeline(
        StandardScaler(),
        SklearnDecisionTreeClassifier(max_depth=4, criterion="gini", random_state=438),
    )

    student_res = evaluate_supervised_estimator(
        dataset,
        config,
        task_name="classification",
        estimator_name="student:decision_tree_classifier",
        estimator=student_pipe,
    )
    ref_res = evaluate_supervised_estimator(
        dataset,
        config,
        task_name="classification",
        estimator_name="reference:decision_tree",
        estimator=ref_pipe,
    )

    assert student_res.metric_name == "balanced_accuracy"
    assert 0.5 < student_res.metric_value <= 1.0
    # Deterministic feature-index tie-breaking can select an equivalent split on small
    # wine subsets, so predictions and balanced accuracy closely align within tolerance.
    assert abs(student_res.metric_value - ref_res.metric_value) <= 0.15


def test_decision_tree_regressor_analytic_validation_and_sklearn() -> None:
    assert "decision_tree_regressor" in registered_student_algorithms()
    rgr = create_student_algorithm(
        "decision_tree_regressor", max_depth=1, min_samples_leaf=1
    )
    assert isinstance(rgr, DecisionTreeRegressor)
    assert clone(rgr).max_depth == 1

    # Hand-computable 1D step split at midpoint 2.5 -> leaf means [1.0, 5.0].
    x = np.array([[1.0], [2.0], [3.0], [4.0]])
    y = np.array([0.0, 2.0, 4.0, 6.0])
    stump = DecisionTreeRegressor(max_depth=1).fit(x, y)
    assert stump.get_depth() == 1
    assert stump.get_n_leaves() == 2
    assert stump.tree_.threshold == pytest.approx(2.5)
    np.testing.assert_allclose(stump.predict([[1.5], [3.5]]), [1.0, 5.0])

    with pytest.raises(RuntimeError, match="fit must be called"):
        DecisionTreeRegressor().predict([[1.0]])
    with pytest.raises(ValueError, match="max_depth"):
        DecisionTreeRegressor(max_depth=-1)
    for bad_mf in ("bad", -1, 0, 1.5, 0.0, float("nan"), True):
        with pytest.raises(ValueError, match="max_features"):
            DecisionTreeRegressor(max_features=bad_mf)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="finite"):
        DecisionTreeRegressor().fit([[1.0], [2.0]], [1.0, np.nan])

    rng = np.random.default_rng(438)
    x_reg = rng.normal(size=(120, 4))
    y_reg = np.where(x_reg[:, 0] > 0.0, 3.0, -2.0) + 0.5 * x_reg[:, 1]
    student_reg = DecisionTreeRegressor(max_depth=3, min_samples_leaf=5).fit(
        x_reg[:90], y_reg[:90]
    )
    sk_reg = SklearnDecisionTreeRegressor(
        max_depth=3, min_samples_leaf=5, random_state=438
    ).fit(x_reg[:90], y_reg[:90])
    np.testing.assert_allclose(
        student_reg.predict(x_reg[90:]), sk_reg.predict(x_reg[90:]), atol=1e-12
    )

    # max_features subsampling is deterministic for a fixed random_state.
    sub1 = DecisionTreeRegressor(max_depth=3, max_features="sqrt", random_state=42).fit(
        x_reg, y_reg
    )
    sub2 = DecisionTreeRegressor(max_depth=3, max_features="sqrt", random_state=42).fit(
        x_reg, y_reg
    )
    np.testing.assert_array_equal(sub1.predict(x_reg), sub2.predict(x_reg))
