"""Unit, analytic, failure-mode, and differential tests for student PCA."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.decomposition import PCA as SklearnPCA
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dsm_project.algorithms import (
    PCA,
    RidgeRegressor,
    create_student_algorithm,
    registered_student_algorithms,
)
from dsm_project.algorithms.student import PCA as StudentPackagePCA


def test_pca_registry_exports_and_clone() -> None:
    assert "pca" in registered_student_algorithms()
    estimator = create_student_algorithm("pca", n_components=2, random_state=438)
    assert isinstance(estimator, PCA)
    assert PCA is StudentPackagePCA
    assert estimator.n_components == 2
    assert estimator.random_state == 438

    cloned = clone(estimator)
    assert isinstance(cloned, PCA)
    assert cloned.get_params() == estimator.get_params()


def test_pca_hand_computable_axes_variance_and_reconstruction() -> None:
    # Centered data lies on y = x with orthogonal spread 0 along (-1, 1)/sqrt(2):
    # Centered matrix X_c = [[-2, -2], [0, 0], [2, 2]] ->
    # s_1 = sqrt(16) = 4.0, lambda_1 = 16 / 2 = 8.0, lambda_2 = 0.0.
    features = np.array([[0.0, 1.0], [2.0, 3.0], [4.0, 5.0]])

    pca_full = PCA().fit(features)
    assert pca_full.n_components_ == 2
    assert pca_full.n_features_in_ == 2
    assert pca_full.n_samples_fit_ == 3
    np.testing.assert_allclose(pca_full.mean_, [2.0, 3.0])
    np.testing.assert_allclose(pca_full.singular_values_, [4.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(pca_full.explained_variance_, [8.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(
        pca_full.explained_variance_ratio_, [1.0, 0.0], atol=1e-12
    )
    assert pca_full.score(features) == pytest.approx(0.0, abs=1e-12)

    # Rank-1 projection recovers features exactly because second singular value is 0.
    pca_one = PCA(n_components=1)
    scores = pca_one.fit_transform(features)
    assert scores.shape == (3, 1)
    np.testing.assert_allclose(np.abs(pca_one.components_[0]), [1 / np.sqrt(2)] * 2)
    reconstructed = pca_one.inverse_transform(scores)
    np.testing.assert_allclose(reconstructed, features, atol=1e-12)
    assert pca_one.score(features) == pytest.approx(0.0, abs=1e-12)


def test_pca_rejects_invalid_hyperparameters_shapes_and_unfitted() -> None:
    for bad_comp in (0, -1, True, 1.5, "mle"):
        with pytest.raises(ValueError, match="n_components"):
            PCA(n_components=bad_comp)  # type: ignore[arg-type]
    for bad_seed in (-1, True, 2.5):
        with pytest.raises(ValueError, match="random_state"):
            PCA(random_state=bad_seed)  # type: ignore[arg-type]

    with pytest.raises(RuntimeError, match="fit must be called"):
        PCA(n_components=1).transform([[1.0, 2.0]])
    with pytest.raises(RuntimeError, match="fit must be called"):
        PCA(n_components=1).inverse_transform([[1.0]])
    with pytest.raises(RuntimeError, match="fit must be called"):
        PCA(n_components=1).score([[1.0, 2.0]])

    with pytest.raises(ValueError, match="n_components=4 must be <= min"):
        PCA(n_components=4).fit([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])

    with pytest.raises(ValueError, match="finite"):
        PCA(n_components=1).fit([[1.0, np.nan], [2.0, 3.0]])

    fitted = PCA(n_components=1).fit([[0.0, 1.0, 2.0], [2.0, 3.0, 4.0]])
    with pytest.raises(ValueError, match="Expected 3 features"):
        fitted.transform([[1.0, 2.0]])
    with pytest.raises(ValueError, match="Expected 1 components"):
        fitted.inverse_transform([[1.0, 2.0]])

    model = PCA(n_components=1).set_params(n_components=0)
    with pytest.raises(ValueError, match="n_components"):
        model.fit([[0.0, 1.0], [1.0, 2.0]])

    # NumPy integer hyperparameters are accepted cleanly.
    np_pca = PCA(n_components=np.int64(1), random_state=np.int64(42)).fit(
        [[0.0, 1.0], [1.0, 2.0], [2.0, 3.0]]
    )
    assert np_pca.n_components_ == 1


def test_pca_reproducibility_constant_input_and_pipeline_composition() -> None:
    rng = np.random.default_rng(438)
    features = rng.normal(size=(40, 5))

    first = PCA(n_components=3, random_state=438).fit(features)
    second = PCA(n_components=3, random_state=438).fit(features)
    np.testing.assert_allclose(first.components_, second.components_)
    np.testing.assert_allclose(first.transform(features), second.transform(features))

    # Constant matrix has zero variance; explained_variance_ratio_ must be finite 0s.
    constant = np.ones((5, 3))
    const_pca = PCA(n_components=2).fit(constant)
    np.testing.assert_allclose(const_pca.explained_variance_, [0.0, 0.0])
    np.testing.assert_allclose(const_pca.explained_variance_ratio_, [0.0, 0.0])

    # Unsupervised pipeline without targets works (_requires_target = False).
    unsup_pipe = make_pipeline(StandardScaler(), PCA(n_components=2)).fit(features)
    assert unsup_pipe.transform(features).shape == (40, 2)

    # Supervised pipeline with PCA -> RidgeRegressor works end-to-end.
    targets = features[:, 0] * 1.5 - features[:, 1] * 0.7
    sup_pipe = make_pipeline(
        StandardScaler(),
        PCA(n_components=3),
        RidgeRegressor(alpha=0.1),
    ).fit(features, targets)
    assert sup_pipe.predict(features).shape == (40,)


def test_pca_matches_sklearn_reference_up_to_axis_sign() -> None:
    # Simulate 6 standardized pre-outcome share-style features.
    # Principal axes are unique up to sign (+v vs -v); align signs before
    # comparing components and projected scores. Note: student PCA.score
    # returns negative MSE of reconstruction rather than Tipping-Bishop log-likelihood.
    rng = np.random.default_rng(2025)
    raw = rng.normal(
        loc=[45.0, 30.0, 15.0, 10.0, 62.0, 14.0],
        scale=[8.0, 5.0, 6.0, 3.0, 10.0, 4.0],
        size=(60, 6),
    )
    scaled = StandardScaler().fit_transform(raw)

    student = PCA(n_components=3, random_state=438).fit(scaled)
    reference = SklearnPCA(n_components=3, svd_solver="full").fit(scaled)

    np.testing.assert_allclose(student.mean_, reference.mean_, atol=1e-12)
    np.testing.assert_allclose(
        student.singular_values_, reference.singular_values_, atol=1e-10
    )
    np.testing.assert_allclose(
        student.explained_variance_, reference.explained_variance_, atol=1e-10
    )
    np.testing.assert_allclose(
        student.explained_variance_ratio_,
        reference.explained_variance_ratio_,
        atol=1e-10,
    )

    z_student = student.transform(scaled)
    z_reference = reference.transform(scaled)
    for idx in range(3):
        dot = float(np.dot(student.components_[idx], reference.components_[idx]))
        sign = 1.0 if dot >= 0.0 else -1.0
        np.testing.assert_allclose(
            student.components_[idx] * sign, reference.components_[idx], atol=1e-10
        )
        np.testing.assert_allclose(
            z_student[:, idx] * sign, z_reference[:, idx], atol=1e-10
        )

    np.testing.assert_allclose(
        student.inverse_transform(z_student),
        reference.inverse_transform(z_reference),
        atol=1e-10,
    )
