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


def test_gradient_boosting_classifier_analytic_newton_leaf_and_determinism() -> None:
    # Balanced binary target [0, 0, 1, 1] -> init_logit = 0.0, p0 = 0.5,
    # residuals = [-0.5, -0.5, +0.5, +0.5], Hessian sum = 2 * 0.25 = 0.5 per leaf,
    # so Newton leaf updates are [-1.0/0.5, +1.0/0.5] = [-2.0, +2.0].
    # With learning_rate=0.5, stage-1 logits = [-1.0, -1.0, +1.0, +1.0].
    x = np.array([[0.0], [1.0], [3.0], [4.0]])
    y = np.array([0, 0, 1, 1])

    gbc = GradientBoostingClassifier(
        n_estimators=1, learning_rate=0.5, max_depth=1, random_state=42
    ).fit(x, y)
    assert gbc.init_logit_ == pytest.approx(0.0)
    expected_p1 = 1.0 / (1.0 + np.exp(-np.array([-1.0, -1.0, 1.0, 1.0])))
    np.testing.assert_allclose(gbc.predict_proba(x)[:, 1], expected_p1, atol=1e-12)
    np.testing.assert_array_equal(gbc.predict(x), [0, 0, 1, 1])
    assert gbc.train_loss_[0] == pytest.approx(
        float(np.logaddexp(0.0, -1.0)), abs=1e-12
    )

    x_cls, y_cls = make_classification(
        n_samples=80, n_features=5, n_informative=3, n_redundant=0, random_state=438
    )
    gbc_a = GradientBoostingClassifier(
        n_estimators=15, learning_rate=0.1, max_depth=2, subsample=0.8, random_state=42
    ).fit(x_cls, y_cls)
    gbc_b = GradientBoostingClassifier(
        n_estimators=15, learning_rate=0.1, max_depth=2, subsample=0.8, random_state=42
    ).fit(x_cls, y_cls)
    np.testing.assert_allclose(gbc_a.predict_proba(x_cls), gbc_b.predict_proba(x_cls))
    np.testing.assert_allclose(gbc_a.train_loss_, gbc_b.train_loss_)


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
    with pytest.raises(ValueError, match="learning_rate"):
        GradientBoostingRegressor(learning_rate="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="subsample"):
        GradientBoostingClassifier(subsample=1.5)
    with pytest.raises(ValueError, match="subsample"):
        GradientBoostingClassifier(subsample="bad")  # type: ignore[arg-type]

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
    with pytest.raises(RuntimeError, match="fit must be called"):
        GradientBoostingRegressor().staged_predict([[1.0, 2.0]])
    with pytest.raises(RuntimeError, match="fit must be called"):
        GradientBoostingClassifier().staged_predict([[1.0, 2.0]])
    with pytest.raises(RuntimeError, match="fit must be called"):
        GradientBoostingClassifier().staged_predict_proba([[1.0, 2.0]])

    with pytest.raises(ValueError, match="two classes"):
        GradientBoostingClassifier(n_estimators=5).fit([[0.0], [1.0], [2.0]], [0, 1, 2])
    with pytest.raises(ValueError, match="two classes"):
        GradientBoostingClassifier(n_estimators=5).fit([[0.0], [1.0]], [1, 1])
    with pytest.raises(ValueError, match="missing"):
        RandomForestClassifier(n_estimators=3).fit(
            [[0.0], [1.0]], np.array([0, np.nan], dtype=object)
        )
    with pytest.raises(ValueError, match="missing"):
        GradientBoostingClassifier(n_estimators=3).fit(
            [[0.0], [1.0]], np.array([0, np.nan], dtype=object)
        )
    for bad_x in ([1.0, 2.0], [[0.0, np.nan], [1.0, 2.0]]):
        with pytest.raises(ValueError):
            RandomForestRegressor(n_estimators=3).fit(bad_x, [0.0, 1.0])
        with pytest.raises(ValueError):
            GradientBoostingRegressor(n_estimators=3).fit(bad_x, [0.0, 1.0])

    # Constant target regression works deterministically without NaNs.
    const_rf = RandomForestRegressor(n_estimators=5, random_state=42).fit(
        [[0.0], [1.0], [2.0], [3.0]], [7.0, 7.0, 7.0, 7.0]
    )
    np.testing.assert_allclose(const_rf.predict([[1.5]]), [7.0])
    const_gb = GradientBoostingRegressor(n_estimators=5, random_state=42).fit(
        [[0.0], [1.0], [2.0], [3.0]], [7.0, 7.0, 7.0, 7.0]
    )
    np.testing.assert_allclose(const_gb.predict([[1.5]]), [7.0])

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
    assert abs(rf_rgr.score(xr_te, yr_te) - sk_rf_rgr.score(xr_te, yr_te)) <= 0.12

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

    # Stochastic subsampling (< 1.0) runs cleanly and preserves determinism.
    gbr_sub = GradientBoostingRegressor(
        n_estimators=15, learning_rate=0.1, max_depth=2, subsample=0.7, random_state=42
    ).fit(x_reg, y_reg)
    gbr_sub2 = GradientBoostingRegressor(
        n_estimators=15, learning_rate=0.1, max_depth=2, subsample=0.7, random_state=42
    ).fit(x_reg, y_reg)
    np.testing.assert_allclose(gbr_sub.predict(x_reg), gbr_sub2.predict(x_reg))

    gbc_sub = GradientBoostingClassifier(
        n_estimators=15, learning_rate=0.1, max_depth=2, subsample=0.7, random_state=42
    ).fit(x_cls, y_cls)
    assert gbc_sub.predict_proba(x_cls).shape == (120, 2)

    # Refitting with oob_score=False clears stale oob_*_ attributes.
    rf_cls.set_params(oob_score=False).fit(x_cls, y_cls)
    assert not hasattr(rf_cls, "oob_score_")
    assert not hasattr(rf_cls, "oob_decision_function_")
    rf_reg.set_params(oob_score=False).fit(x_reg, y_reg)
    assert not hasattr(rf_reg, "oob_score_")
    assert not hasattr(rf_reg, "oob_prediction_")
