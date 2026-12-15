"""Unit, analytic, failure-mode, and differential tests for student k-NN estimators."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.datasets import make_classification, make_regression
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dsm_project.algorithms import (
    KNNClassifier,
    KNNRegressor,
    create_student_algorithm,
    registered_student_algorithms,
)


def test_knn_registry_exports_and_clone() -> None:
    reg = registered_student_algorithms()
    assert "knn_classifier" in reg
    assert "knn_regressor" in reg

    clf = create_student_algorithm(
        "knn_classifier", n_neighbors=3, weights="distance", metric="manhattan"
    )
    assert isinstance(clf, KNNClassifier)
    cloned_clf = clone(clf)
    assert cloned_clf.n_neighbors == 3
    assert cloned_clf.weights == "distance"
    assert cloned_clf.metric == "manhattan"

    rgr = create_student_algorithm("knn_regressor", n_neighbors=4, weights="uniform")
    assert isinstance(rgr, KNNRegressor)
    assert clone(rgr).n_neighbors == 4


def test_knn_hand_computable_distances_weights_and_tie_break() -> None:
    # 1D points: x = [0, 1, 4, 5], labels = [0, 1, 1, 0], query = [0.5]
    # Distances to 0.5: [0.5, 0.5, 3.5, 4.5] -> k=2 ties between class 0 and 1
    # Deterministic lowest-class tie-break selects class 0.
    x_train = np.array([[0.0], [1.0], [4.0], [5.0]])
    y_cls = np.array([0, 1, 1, 0])
    clf = KNNClassifier(n_neighbors=2, weights="uniform").fit(x_train, y_cls)
    np.testing.assert_allclose(clf.predict_proba([[0.5]]), [[0.5, 0.5]])
    np.testing.assert_array_equal(clf.predict([[0.5]]), [0])

    # Distance-weighted regression with exact match + non-exact query:
    # Query [0.0] matches row 0 exactly -> predicts y[0] = 10.0.
    # Query [2.0] has distances [2.0, 1.0, 2.0, 3.0]; k=2 nearest are x=1 (d=1, y=20)
    # and x=0 (d=2, y=10) -> weights [2/3, 1/3] -> (2/3)*20 + (1/3)*10 = 50/3.
    y_reg = np.array([10.0, 20.0, 40.0, 50.0])
    rgr = KNNRegressor(n_neighbors=2, weights="distance", metric="manhattan").fit(
        x_train, y_reg
    )
    preds = rgr.predict([[0.0], [2.0]])
    np.testing.assert_allclose(preds, [10.0, 50.0 / 3.0], atol=1e-12)


def test_knn_rejects_invalid_params_shapes_and_unfitted() -> None:
    for bad_k in (0, -3, True, 2.5):
        with pytest.raises(ValueError, match="n_neighbors"):
            KNNClassifier(n_neighbors=bad_k)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="weights"):
        KNNRegressor(weights="gaussian")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="metric"):
        KNNClassifier(metric="cosine")  # type: ignore[arg-type]

    for est in (KNNClassifier(), KNNRegressor()):
        with pytest.raises(RuntimeError, match="fit must be called"):
            est.predict([[1.0, 2.0]])
    with pytest.raises(RuntimeError, match="fit must be called"):
        KNNClassifier().predict_proba([[1.0, 2.0]])

    with pytest.raises(ValueError, match="exceed"):
        KNNClassifier(n_neighbors=5).fit([[0.0], [1.0]], [0, 1])
    with pytest.raises(ValueError, match="finite"):
        KNNRegressor(n_neighbors=1).fit([[0.0], [1.0]], [0.0, np.nan])
    with pytest.raises(ValueError, match="missing"):
        KNNClassifier(n_neighbors=1).fit([[0.0], [1.0]], [0, None])
    with pytest.raises(ValueError, match="missing"):
        KNNClassifier(n_neighbors=1).fit(
            [[0.0], [1.0]], np.array([0, np.nan], dtype=object)
        )

    fitted = KNNClassifier(n_neighbors=1).fit([[0.0, 1.0], [2.0, 3.0]], ["a", "b"])
    with pytest.raises(ValueError, match="wrong shape"):
        fitted.predict([[0.0, 1.0, 2.0]])
    fitted.set_params(n_neighbors=10)
    with pytest.raises(ValueError, match="exceed"):
        fitted.predict_proba([[0.0, 1.0]])

    fitted_reg = KNNRegressor(n_neighbors=1).fit([[0.0], [1.0]], [0.0, 1.0])
    fitted_reg.set_params(n_neighbors=5)
    with pytest.raises(ValueError, match="exceed"):
        fitted_reg.predict([[0.5]])


@pytest.mark.parametrize("weights", ["uniform", "distance"])
@pytest.mark.parametrize("metric", ["euclidean", "manhattan"])
def test_knn_matches_sklearn_differentially(weights: str, metric: str) -> None:
    x_cls, y_cls = make_classification(
        n_samples=90,
        n_features=4,
        n_informative=3,
        n_redundant=0,
        n_classes=3,
        random_state=438,
    )
    x_tr, x_te = x_cls[:70], x_cls[70:]
    y_tr = y_cls[:70]

    student_clf = KNNClassifier(
        n_neighbors=5,
        weights=weights,  # type: ignore[arg-type]
        metric=metric,  # type: ignore[arg-type]
    ).fit(x_tr, y_tr)
    sk_clf = KNeighborsClassifier(n_neighbors=5, weights=weights, metric=metric).fit(
        x_tr, y_tr
    )

    np.testing.assert_allclose(
        student_clf.predict_proba(x_te), sk_clf.predict_proba(x_te), atol=1e-12
    )
    np.testing.assert_array_equal(student_clf.predict(x_te), sk_clf.predict(x_te))
    assert np.allclose(student_clf.predict_proba(x_te).sum(axis=1), 1.0)

    x_reg, y_reg = make_regression(
        n_samples=90, n_features=4, noise=2.0, random_state=438
    )
    student_rgr = make_pipeline(
        StandardScaler(),
        KNNRegressor(
            n_neighbors=5,
            weights=weights,  # type: ignore[arg-type]
            metric=metric,  # type: ignore[arg-type]
        ),
    ).fit(x_reg[:70], y_reg[:70])
    sk_rgr = make_pipeline(
        StandardScaler(),
        KNeighborsRegressor(n_neighbors=5, weights=weights, metric=metric),
    ).fit(x_reg[:70], y_reg[:70])
    np.testing.assert_allclose(
        student_rgr.predict(x_reg[70:]), sk_rgr.predict(x_reg[70:]), atol=1e-12
    )
