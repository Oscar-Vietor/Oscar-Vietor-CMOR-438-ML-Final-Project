"""Unit, analytic, failure-mode, and differential tests for student ensembles."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.datasets import make_classification, make_regression
from sklearn.ensemble import (
    GradientBoostingClassifier as SklearnGBClassifier,
)
from sklearn.ensemble import (
    GradientBoostingRegressor as SklearnGBRegressor,
)
from sklearn.ensemble import (
    RandomForestClassifier as SklearnRFClassifier,
)
from sklearn.ensemble import (
    RandomForestRegressor as SklearnRFRegressor,
)

from dsm_project.algorithms import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
    create_student_algorithm,
    registered_student_algorithms,
)


def test_ensemble_registry_exports_and_clone() -> None:
    reg = registered_student_algorithms()
    for name in (
        "random_forest_classifier",
        "random_forest_regressor",
        "gradient_boosting_regressor",
        "gradient_boosting_classifier",
    ):
        assert name in reg

    rf = create_student_algorithm(
        "random_forest_classifier", n_estimators=10, max_depth=3, random_state=42
    )
    assert isinstance(rf, RandomForestClassifier)
    assert clone(rf).n_estimators == 10

    gbr = create_student_algorithm(
        "gradient_boosting_regressor",
        n_estimators=10,
        learning_rate=0.2,
        max_depth=2,
    )
    assert isinstance(gbr, GradientBoostingRegressor)
    assert clone(gbr).learning_rate == 0.2


def test_gradient_boosting_hand_computable_one_step_residual() -> None:
    # y = [0, 0, 10, 10] -> init = 5.0, residuals = [-5, -5, 5, 5].
    # One depth-1 stump with learning_rate=0.5 fits leaf means [-5, +5] ->
    # predictions = 5.0 + 0.5 * [-5, -5, 5, 5] = [2.5, 2.5, 7.5, 7.5].
    x = np.array([[0.0], [1.0], [3.0], [4.0]])
    y = np.array([0.0, 0.0, 10.0, 10.0])

    gbr = GradientBoostingRegressor(
        n_estimators=1, learning_rate=0.5, max_depth=1, random_state=42
    ).fit(x, y)
    assert gbr.init_prediction_ == pytest.approx(5.0)
    np.testing.assert_allclose(gbr.predict(x), [2.5, 2.5, 7.5, 7.5])
    assert gbr.train_loss_[0] == pytest.approx(6.25)


def test_ensemble_determinism_and_monotonic_loss() -> None:
    x_reg, y_reg = make_regression(
        n_samples=100, n_features=5, noise=5.0, random_state=438
    )
    rf1 = RandomForestRegressor(n_estimators=15, max_depth=4, random_state=42).fit(
        x_reg, y_reg
    )
    rf2 = RandomForestRegressor(n_estimators=15, max_depth=4, random_state=42).fit(
        x_reg, y_reg
    )
    np.testing.assert_array_equal(rf1.predict(x_reg), rf2.predict(x_reg))

    gbr = GradientBoostingRegressor(
        n_estimators=20, learning_rate=0.1, max_depth=2, random_state=42
    ).fit(x_reg, y_reg)
    assert gbr.train_loss_[-1] < gbr.train_loss_[0]
    assert all(
        gbr.train_loss_[i] <= gbr.train_loss_[i - 1] + 1e-12
        for i in range(1, len(gbr.train_loss_))
    )

    x_cls, y_cls = make_classification(
        n_samples=100, n_features=5, n_informative=3, n_redundant=0, random_state=438
    )
    gbc = GradientBoostingClassifier(
        n_estimators=20, learning_rate=0.1, max_depth=2, random_state=42
    ).fit(x_cls, y_cls)
    assert gbc.train_loss_[-1] < gbc.train_loss_[0]
    proba = gbc.predict_proba(x_cls)
    assert proba.shape == (100, 2)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)


def test_ensembles_reject_invalid_params_shapes_and_unfitted() -> None:
    with pytest.raises(ValueError, match="n_estimators"):
        RandomForestClassifier(n_estimators=0)
    with pytest.raises(ValueError, match="learning_rate"):
        GradientBoostingRegressor(learning_rate=0.0)
    with pytest.raises(ValueError, match="subsample"):
        GradientBoostingClassifier(subsample=1.5)

    for est in (
        RandomForestClassifier(),
        RandomForestRegressor(),
        GradientBoostingRegressor(),
        GradientBoostingClassifier(),
    ):
        with pytest.raises(RuntimeError, match="fit must be called"):
            est.predict([[1.0, 2.0]])
    for clf in (RandomForestClassifier(), GradientBoostingClassifier()):
        with pytest.raises(RuntimeError, match="fit must be called"):
            clf.predict_proba([[1.0, 2.0]])

    with pytest.raises(ValueError, match="two classes"):
        GradientBoostingClassifier(n_estimators=5).fit([[0.0], [1.0], [2.0]], [0, 1, 2])

    fitted = RandomForestRegressor(n_estimators=5, random_state=42).fit(
        [[0.0, 1.0], [2.0, 3.0]], [1.0, 2.0]
    )
    with pytest.raises(ValueError, match="wrong shape"):
        fitted.predict([[0.0, 1.0, 2.0]])


def test_ensembles_agree_with_sklearn_on_synthetic_benchmarks() -> None:
    x_cls, y_cls = make_classification(
        n_samples=160,
        n_features=6,
        n_informative=4,
        n_redundant=0,
        random_state=438,
    )
    x_tr, x_te, y_tr, y_te = x_cls[:120], x_cls[120:], y_cls[:120], y_cls[120:]

    rf_clf = RandomForestClassifier(n_estimators=40, max_depth=5, random_state=438).fit(
        x_tr, y_tr
    )
    sk_rf_clf = SklearnRFClassifier(n_estimators=40, max_depth=5, random_state=438).fit(
        x_tr, y_tr
    )
    assert rf_clf.score(x_te, y_te) >= 0.75
    assert abs(rf_clf.score(x_te, y_te) - sk_rf_clf.score(x_te, y_te)) <= 0.15

    gb_clf = GradientBoostingClassifier(
        n_estimators=40, learning_rate=0.1, max_depth=2, random_state=438
    ).fit(x_tr, y_tr)
    sk_gb_clf = SklearnGBClassifier(
        n_estimators=40, learning_rate=0.1, max_depth=2, random_state=438
    ).fit(x_tr, y_tr)
    np.testing.assert_allclose(
        gb_clf.predict_proba(x_te), sk_gb_clf.predict_proba(x_te), atol=5e-3
    )

    x_reg, y_reg = make_regression(
        n_samples=160, n_features=6, n_informative=4, noise=4.0, random_state=438
    )
    xr_tr, xr_te, yr_tr, yr_te = x_reg[:120], x_reg[120:], y_reg[:120], y_reg[120:]

    rf_rgr = RandomForestRegressor(n_estimators=40, max_depth=6, random_state=438).fit(
        xr_tr, yr_tr
    )
    sk_rf_rgr = SklearnRFRegressor(n_estimators=40, max_depth=6, random_state=438).fit(
        xr_tr, yr_tr
    )
    assert rf_rgr.score(xr_te, yr_te) >= 0.65
    assert abs(rf_rgr.score(xr_te, yr_te) - sk_rf_rgr.score(xr_te, yr_te)) <= 0.20

    gb_rgr = GradientBoostingRegressor(
        n_estimators=40, learning_rate=0.1, max_depth=2, random_state=438
    ).fit(xr_tr, yr_tr)
    sk_gb_rgr = SklearnGBRegressor(
        n_estimators=40, learning_rate=0.1, max_depth=2, random_state=438
    ).fit(xr_tr, yr_tr)
    gb_pred = gb_rgr.predict(xr_te)
    sk_gb_pred = sk_gb_rgr.predict(xr_te)
    assert np.median(np.abs(gb_pred - sk_gb_pred)) < 1e-4
    assert abs(gb_rgr.score(xr_te, yr_te) - sk_gb_rgr.score(xr_te, yr_te)) <= 0.05


def test_random_forest_oob_and_gradient_boosting_staged_outputs() -> None:
    x_cls, y_cls = make_classification(
        n_samples=120, n_features=6, n_informative=4, random_state=438
    )
    rf_cls = RandomForestClassifier(
        n_estimators=25, max_depth=5, oob_score=True, random_state=438
    ).fit(x_cls, y_cls)
    assert rf_cls.oob_decision_function_.shape == (120, 2)
    assert 0.6 <= rf_cls.oob_score_ <= 1.0

    gb_cls = GradientBoostingClassifier(
        n_estimators=10, learning_rate=0.15, max_depth=2, random_state=438
    ).fit(x_cls, y_cls)
    staged_probs = gb_cls.staged_predict_proba(x_cls)
    staged_labels = gb_cls.staged_predict(x_cls)
    assert len(staged_probs) == 10
    assert len(staged_labels) == 10
    np.testing.assert_allclose(staged_probs[-1], gb_cls.predict_proba(x_cls))
    np.testing.assert_array_equal(staged_labels[-1], gb_cls.predict(x_cls))

    x_reg, y_reg = make_regression(
        n_samples=120, n_features=5, noise=3.0, random_state=438
    )
    rf_reg = RandomForestRegressor(
        n_estimators=25, max_depth=5, oob_score=True, random_state=438
    ).fit(x_reg, y_reg)
    assert rf_reg.oob_prediction_.shape == (120,)
    assert rf_reg.oob_score_ > 0.3

    gb_reg = GradientBoostingRegressor(
        n_estimators=10, learning_rate=0.15, max_depth=2, random_state=438
    ).fit(x_reg, y_reg)
    staged_preds = gb_reg.staged_predict(x_reg)
    assert len(staged_preds) == 10
    np.testing.assert_allclose(staged_preds[-1], gb_reg.predict(x_reg))
    assert float(np.mean((y_reg - staged_preds[-1]) ** 2)) < float(
        np.mean((y_reg - staged_preds[0]) ** 2)
    )
