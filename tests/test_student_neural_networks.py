"""Unit, gradient-check, failure-mode, and differential tests for student MLPs."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.datasets import make_classification, make_regression
from sklearn.neural_network import (
    MLPClassifier as SklearnMLPClassifier,
)
from sklearn.neural_network import (
    MLPRegressor as SklearnMLPRegressor,
)
from sklearn.preprocessing import StandardScaler

from dsm_project.algorithms import (
    MLPClassifier,
    MLPRegressor,
    create_student_algorithm,
    registered_student_algorithms,
)


def test_mlp_registry_exports_and_clone() -> None:
    reg = registered_student_algorithms()
    assert "mlp_classifier" in reg
    assert "mlp_regressor" in reg

    clf = create_student_algorithm(
        "mlp_classifier",
        hidden_layer_sizes=(16, 8),
        activation="tanh",
        learning_rate_init=0.05,
        random_state=42,
    )
    assert isinstance(clf, MLPClassifier)
    cloned = clone(clf)
    assert cloned.hidden_layer_sizes == (16, 8)
    assert cloned.activation == "tanh"

    rgr = create_student_algorithm("mlp_regressor", hidden_layer_sizes=(12,))
    assert isinstance(rgr, MLPRegressor)
    assert clone(rgr).hidden_layer_sizes == (12,)


def test_mlp_finite_difference_gradient_check() -> None:
    rng = np.random.default_rng(438)
    x = rng.normal(size=(8, 3))
    y_reg = rng.normal(size=8)
    y_cls = np.array([0, 1, 2, 0, 1, 2, 0, 1], dtype=np.int64)

    rgr = MLPRegressor(hidden_layer_sizes=(5,), activation="tanh", alpha=0.01)
    coefs_r, ints_r = rgr._init_weights((3, 5, 1), rng)
    _, grad_w_r, grad_b_r = rgr._loss_and_grads(x, y_reg, coefs_r, ints_r)

    eps = 1e-6
    for layer_idx in range(len(coefs_r)):
        for i in range(coefs_r[layer_idx].shape[0]):
            for j in range(coefs_r[layer_idx].shape[1]):
                orig = coefs_r[layer_idx][i, j]
                coefs_r[layer_idx][i, j] = orig + eps
                loss_plus, _, _ = rgr._loss_and_grads(x, y_reg, coefs_r, ints_r)
                coefs_r[layer_idx][i, j] = orig - eps
                loss_minus, _, _ = rgr._loss_and_grads(x, y_reg, coefs_r, ints_r)
                coefs_r[layer_idx][i, j] = orig
                num_grad = (loss_plus - loss_minus) / (2.0 * eps)
                assert grad_w_r[layer_idx][i, j] == pytest.approx(num_grad, abs=1e-6)
        for j in range(ints_r[layer_idx].shape[0]):
            orig_b = ints_r[layer_idx][j]
            ints_r[layer_idx][j] = orig_b + eps
            loss_plus, _, _ = rgr._loss_and_grads(x, y_reg, coefs_r, ints_r)
            ints_r[layer_idx][j] = orig_b - eps
            loss_minus, _, _ = rgr._loss_and_grads(x, y_reg, coefs_r, ints_r)
            ints_r[layer_idx][j] = orig_b
            num_grad_b = (loss_plus - loss_minus) / (2.0 * eps)
            assert grad_b_r[layer_idx][j] == pytest.approx(num_grad_b, abs=1e-6)

    clf = MLPClassifier(hidden_layer_sizes=(4,), activation="logistic", alpha=0.01)
    coefs_c, ints_c = clf._init_weights((3, 4, 3), rng)
    _, grad_w_c, grad_b_c = clf._loss_and_grads(x, y_cls, 3, coefs_c, ints_c)
    for layer_idx in range(len(coefs_c)):
        for i in range(coefs_c[layer_idx].shape[0]):
            for j in range(coefs_c[layer_idx].shape[1]):
                orig = coefs_c[layer_idx][i, j]
                coefs_c[layer_idx][i, j] = orig + eps
                lp, _, _ = clf._loss_and_grads(x, y_cls, 3, coefs_c, ints_c)
                coefs_c[layer_idx][i, j] = orig - eps
                lm, _, _ = clf._loss_and_grads(x, y_cls, 3, coefs_c, ints_c)
                coefs_c[layer_idx][i, j] = orig
                assert grad_w_c[layer_idx][i, j] == pytest.approx(
                    (lp - lm) / (2.0 * eps), abs=1e-6
                )
        for j in range(ints_c[layer_idx].shape[0]):
            orig_b = ints_c[layer_idx][j]
            ints_c[layer_idx][j] = orig_b + eps
            lp, _, _ = clf._loss_and_grads(x, y_cls, 3, coefs_c, ints_c)
            ints_c[layer_idx][j] = orig_b - eps
            lm, _, _ = clf._loss_and_grads(x, y_cls, 3, coefs_c, ints_c)
            ints_c[layer_idx][j] = orig_b
            assert grad_b_c[layer_idx][j] == pytest.approx(
                (lp - lm) / (2.0 * eps), abs=1e-6
            )

    # Binary sigmoid (n_classes == 2) weight and bias finite-difference checks.
    y_bin = np.array([0, 1, 0, 1, 1, 0, 1, 0], dtype=np.int64)
    clf_bin = MLPClassifier(hidden_layer_sizes=(4,), activation="tanh", alpha=0.02)
    coefs_b, ints_b = clf_bin._init_weights((3, 4, 1), rng)
    _, gw_b, gb_b = clf_bin._loss_and_grads(x, y_bin, 2, coefs_b, ints_b)
    for layer_idx in range(len(coefs_b)):
        for i in range(coefs_b[layer_idx].shape[0]):
            for j in range(coefs_b[layer_idx].shape[1]):
                orig = coefs_b[layer_idx][i, j]
                coefs_b[layer_idx][i, j] = orig + eps
                lp, _, _ = clf_bin._loss_and_grads(x, y_bin, 2, coefs_b, ints_b)
                coefs_b[layer_idx][i, j] = orig - eps
                lm, _, _ = clf_bin._loss_and_grads(x, y_bin, 2, coefs_b, ints_b)
                coefs_b[layer_idx][i, j] = orig
                assert gw_b[layer_idx][i, j] == pytest.approx(
                    (lp - lm) / (2.0 * eps), abs=1e-6
                )
        for j in range(ints_b[layer_idx].shape[0]):
            orig_b = ints_b[layer_idx][j]
            ints_b[layer_idx][j] = orig_b + eps
            lp, _, _ = clf_bin._loss_and_grads(x, y_bin, 2, coefs_b, ints_b)
            ints_b[layer_idx][j] = orig_b - eps
            lm, _, _ = clf_bin._loss_and_grads(x, y_bin, 2, coefs_b, ints_b)
            ints_b[layer_idx][j] = orig_b
            assert gb_b[layer_idx][j] == pytest.approx(
                (lp - lm) / (2.0 * eps), abs=1e-6
            )


def test_mlp_minibatch_l2_scaling_matches_full_dataset_objective() -> None:
    rng = np.random.default_rng(7)
    x = rng.normal(size=(16, 3))
    y_reg = rng.normal(size=16)
    y_cls = np.array([0, 1] * 8, dtype=np.int64)
    alpha = 2.0
    n_total = 16
    batch = slice(0, 4)

    rgr = MLPRegressor(hidden_layer_sizes=(4,), alpha=alpha)
    coefs_r, ints_r = rgr._init_weights((3, 4, 1), rng)
    rgr0 = MLPRegressor(hidden_layer_sizes=(4,), alpha=0.0)
    _, gw_data, _ = rgr0._loss_and_grads(x[batch], y_reg[batch], coefs_r, ints_r)
    _, gw_batch, _ = rgr._loss_and_grads(
        x[batch], y_reg[batch], coefs_r, ints_r, n_total=n_total
    )
    for l_idx in range(len(coefs_r)):
        expected = gw_data[l_idx] + (alpha / n_total) * coefs_r[l_idx]
        np.testing.assert_allclose(gw_batch[l_idx], expected, atol=1e-12)

    clf = MLPClassifier(hidden_layer_sizes=(4,), alpha=alpha)
    coefs_c, ints_c = clf._init_weights((3, 4, 1), rng)
    clf0 = MLPClassifier(hidden_layer_sizes=(4,), alpha=0.0)
    _, gw_c_data, _ = clf0._loss_and_grads(x[batch], y_cls[batch], 2, coefs_c, ints_c)
    _, gw_c_batch, _ = clf._loss_and_grads(
        x[batch], y_cls[batch], 2, coefs_c, ints_c, n_total=n_total
    )
    for l_idx in range(len(coefs_c)):
        expected = gw_c_data[l_idx] + (alpha / n_total) * coefs_c[l_idx]
        np.testing.assert_allclose(gw_c_batch[l_idx], expected, atol=1e-12)


def test_mlp_solves_xor_and_is_deterministic() -> None:
    x_xor = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    y_xor = np.array([0, 1, 1, 0])

    m1 = MLPClassifier(
        hidden_layer_sizes=(8,),
        activation="tanh",
        learning_rate_init=0.1,
        max_iter=600,
        batch_size=4,
        tol=1e-6,
        random_state=438,
    ).fit(x_xor, y_xor)
    m2 = MLPClassifier(
        hidden_layer_sizes=(8,),
        activation="tanh",
        learning_rate_init=0.1,
        max_iter=600,
        batch_size=4,
        tol=1e-6,
        random_state=438,
    ).fit(x_xor, y_xor)

    np.testing.assert_array_equal(m1.predict(x_xor), y_xor)
    np.testing.assert_allclose(m1.predict_proba(x_xor), m2.predict_proba(x_xor))
    assert m1.loss_curve_[-1] < m1.loss_curve_[0]


def test_mlp_rejects_invalid_params_shapes_and_unfitted() -> None:
    with pytest.raises(ValueError, match="hidden_layer_sizes"):
        MLPClassifier(hidden_layer_sizes=())
    with pytest.raises(ValueError, match="activation"):
        MLPRegressor(activation="swish")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="alpha"):
        MLPClassifier(alpha=-0.1)
    with pytest.raises(ValueError, match="alpha"):
        MLPClassifier(alpha="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="learning_rate_init"):
        MLPRegressor(learning_rate_init=0.0)
    with pytest.raises(ValueError, match="learning_rate_init"):
        MLPRegressor(learning_rate_init="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="tol"):
        MLPClassifier(tol="bad")  # type: ignore[arg-type]

    for est in (MLPClassifier(), MLPRegressor()):
        with pytest.raises(RuntimeError, match="fit must be called"):
            est.predict([[1.0, 2.0]])
    with pytest.raises(RuntimeError, match="fit must be called"):
        MLPClassifier().predict_proba([[1.0, 2.0]])

    with pytest.raises(ValueError, match="at least two"):
        MLPClassifier().fit([[0.0], [1.0]], [1, 1])
    with pytest.raises(ValueError, match="missing"):
        MLPClassifier().fit([[0.0], [1.0]], np.array([0, np.nan], dtype=object))
    for bad_x in ([1.0, 2.0], [[0.0, np.nan], [1.0, 2.0]], [[0.0, np.inf], [1.0, 2.0]]):
        with pytest.raises(ValueError):
            MLPClassifier().fit(bad_x, [0, 1])
        with pytest.raises(ValueError):
            MLPRegressor().fit(bad_x, [0.0, 1.0])

    fitted = MLPRegressor(max_iter=10, random_state=42).fit(
        [[0.0, 1.0], [2.0, 3.0]], [0.0, 1.0]
    )
    with pytest.raises(ValueError, match="wrong shape"):
        fitted.predict([[0.0, 1.0, 2.0]])


def test_mlp_agrees_with_sklearn_on_synthetic_benchmarks() -> None:
    x_cls, y_cls = make_classification(
        n_samples=300,
        n_features=6,
        n_informative=4,
        n_redundant=0,
        n_classes=3,
        random_state=438,
    )
    scaler_c = StandardScaler().fit(x_cls[:240])
    xc_tr = scaler_c.transform(x_cls[:240])
    xc_te = scaler_c.transform(x_cls[240:])

    student_clf = MLPClassifier(
        hidden_layer_sizes=(24,),
        activation="relu",
        alpha=1e-2,
        learning_rate_init=0.02,
        max_iter=300,
        random_state=438,
    ).fit(xc_tr, y_cls[:240])
    sk_clf = SklearnMLPClassifier(
        hidden_layer_sizes=(24,),
        activation="relu",
        alpha=1e-2,
        max_iter=2000,
        random_state=438,
    ).fit(xc_tr, y_cls[:240])
    assert student_clf.score(xc_te, y_cls[240:]) >= 0.70
    assert (
        abs(student_clf.score(xc_te, y_cls[240:]) - sk_clf.score(xc_te, y_cls[240:]))
        <= 0.15
    )
    np.testing.assert_allclose(student_clf.predict_proba(xc_te).sum(axis=1), 1.0)

    x_reg, y_reg_raw = make_regression(
        n_samples=180, n_features=5, n_informative=4, noise=2.0, random_state=438
    )
    y_reg = y_reg_raw / 100.0
    scaler_r = StandardScaler().fit(x_reg[:140])
    xr_tr = scaler_r.transform(x_reg[:140])
    xr_te = scaler_r.transform(x_reg[140:])

    student_rgr = MLPRegressor(
        hidden_layer_sizes=(32,),
        activation="relu",
        learning_rate_init=0.01,
        max_iter=400,
        random_state=438,
    ).fit(xr_tr, y_reg[:140])
    sk_rgr = SklearnMLPRegressor(
        hidden_layer_sizes=(32,),
        activation="relu",
        learning_rate_init=0.01,
        max_iter=500,
        random_state=438,
    ).fit(xr_tr, y_reg[:140])
    assert student_rgr.score(xr_te, y_reg[140:]) >= 0.85
    assert (
        abs(student_rgr.score(xr_te, y_reg[140:]) - sk_rgr.score(xr_te, y_reg[140:]))
        <= 0.15
    )
