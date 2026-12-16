"""Unit, analytic, failure-mode, and differential tests for student KMeans."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.cluster import DBSCAN as SklearnDBSCAN
from sklearn.cluster import KMeans as SklearnKMeans
from sklearn.datasets import make_moons
from sklearn.metrics import adjusted_rand_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dsm_project.algorithms import (
    DBSCAN,
    KMeans,
    create_student_algorithm,
    registered_student_algorithms,
)
from dsm_project.algorithms.student import KMeans as StudentPackageKMeans


def test_kmeans_registry_exports_and_clone() -> None:
    assert "kmeans" in registered_student_algorithms()
    estimator = create_student_algorithm(
        "kmeans",
        n_clusters=3,
        max_iter=150,
        tol=1e-5,
        n_init=5,
        random_state=438,
    )
    assert isinstance(estimator, KMeans)
    assert KMeans is StudentPackageKMeans
    assert estimator.n_clusters == 3
    assert estimator.max_iter == 150
    assert estimator.tol == pytest.approx(1e-5)
    assert estimator.n_init == 5
    assert estimator.random_state == 438

    cloned = clone(estimator)
    assert isinstance(cloned, KMeans)
    assert cloned.get_params() == estimator.get_params()


def test_kmeans_hand_computable_centroids_inertia_and_transform() -> None:
    # Two symmetric clusters centered at (0, 0) and (10, 0):
    # Cluster A: (-1, 0), (1, 0), (0, -1), (0, 1) -> center (0, 0), WCSS = 4.0
    # Cluster B: (9, 0), (11, 0), (10, -1), (10, 1) -> center (10, 0), WCSS = 4.0
    features = np.array(
        [
            [-1.0, 0.0],
            [1.0, 0.0],
            [0.0, -1.0],
            [0.0, 1.0],
            [9.0, 0.0],
            [11.0, 0.0],
            [10.0, -1.0],
            [10.0, 1.0],
        ]
    )

    model = KMeans(n_clusters=2, n_init=5, random_state=438).fit(features)
    assert model.n_features_in_ == 2
    assert model.n_samples_fit_ == 8
    assert model.converged_ is True
    assert model.inertia_ == pytest.approx(8.0, abs=1e-10)
    assert model.score(features) == pytest.approx(-8.0, abs=1e-10)

    sorted_centers = model.cluster_centers_[np.argsort(model.cluster_centers_[:, 0])]
    np.testing.assert_allclose(sorted_centers, [[0.0, 0.0], [10.0, 0.0]], atol=1e-10)

    # First 4 points share one label; last 4 points share the other label.
    assert len(set(model.labels_[:4])) == 1
    assert len(set(model.labels_[4:])) == 1
    assert model.labels_[0] != model.labels_[4]

    # Transform returns Euclidean distances to each centroid.
    probe = np.array([[0.0, 0.0], [10.0, 0.0]])
    dists = model.transform(probe)
    assert dists.shape == (2, 2)
    np.testing.assert_allclose(np.sort(dists, axis=1), [[0.0, 10.0], [0.0, 10.0]])

    # fit_predict returns identical labels for fixed random_state.
    labels_fp = KMeans(n_clusters=2, n_init=5, random_state=438).fit_predict(features)
    np.testing.assert_array_equal(labels_fp, model.labels_)


def test_kmeans_rejects_invalid_hyperparameters_shapes_and_unfitted() -> None:
    for bad_k in (0, -1, True, 2.5):
        with pytest.raises(ValueError, match="n_clusters"):
            KMeans(n_clusters=bad_k)  # type: ignore[arg-type]
    for bad_iter in (0, -5, True, 10.5):
        with pytest.raises(ValueError, match="max_iter"):
            KMeans(max_iter=bad_iter)  # type: ignore[arg-type]
    for bad_tol in (-1e-4, np.nan, np.inf, True):
        with pytest.raises(ValueError, match="tol"):
            KMeans(tol=bad_tol)  # type: ignore[arg-type]
    for bad_init in (0, -2, True, 1.5):
        with pytest.raises(ValueError, match="n_init"):
            KMeans(n_init=bad_init)  # type: ignore[arg-type]
    for bad_seed in (-1, True, 3.14):
        with pytest.raises(ValueError, match="random_state"):
            KMeans(random_state=bad_seed)  # type: ignore[arg-type]

    with pytest.raises(RuntimeError, match="fit must be called"):
        KMeans(n_clusters=2).predict([[0.0, 0.0]])
    with pytest.raises(RuntimeError, match="fit must be called"):
        KMeans(n_clusters=2).transform([[0.0, 0.0]])
    with pytest.raises(RuntimeError, match="fit must be called"):
        KMeans(n_clusters=2).score([[0.0, 0.0]])

    with pytest.raises(ValueError, match="n_samples=2 must be >= n_clusters=3"):
        KMeans(n_clusters=3).fit([[0.0, 0.0], [1.0, 1.0]])

    with pytest.raises(ValueError, match="finite"):
        KMeans(n_clusters=2).fit([[0.0, np.nan], [1.0, 2.0], [3.0, 4.0]])

    fitted = KMeans(n_clusters=2, random_state=438).fit(
        [[0.0, 0.0], [0.5, 0.0], [5.0, 5.0]]
    )
    with pytest.raises(ValueError, match="Expected 2 features"):
        fitted.predict([[1.0, 2.0, 3.0]])

    # set_params followed by fit must also re-validate invalid hyperparameters.
    model = KMeans(n_clusters=2).set_params(n_clusters=0)
    with pytest.raises(ValueError, match="n_clusters"):
        model.fit([[0.0, 0.0], [1.0, 1.0]])

    # NumPy integer hyperparameters are accepted cleanly.
    np_km = KMeans(
        n_clusters=np.int64(2),
        max_iter=np.int64(20),
        n_init=np.int64(2),
        random_state=np.int64(42),
    ).fit([[0.0, 0.0], [0.2, 0.1], [5.0, 5.0]])
    assert np_km.labels_.shape == (3,)


def test_kmeans_reproducibility_pipeline_and_duplicate_points() -> None:
    rng = np.random.default_rng(438)
    blobs = np.vstack(
        [
            rng.normal(loc=[-3.0, 0.0, 1.0], scale=0.35, size=(20, 3)),
            rng.normal(loc=[3.0, 2.0, -1.0], scale=0.35, size=(20, 3)),
            rng.normal(loc=[0.0, -3.5, 2.5], scale=0.35, size=(20, 3)),
        ]
    )

    first = KMeans(n_clusters=3, n_init=10, random_state=438).fit(blobs)
    second = KMeans(n_clusters=3, n_init=10, random_state=438).fit(blobs)
    np.testing.assert_allclose(first.cluster_centers_, second.cluster_centers_)
    np.testing.assert_array_equal(first.labels_, second.labels_)
    assert first.inertia_ == pytest.approx(second.inertia_)

    # Pipeline compatibility without supplying y.
    pipeline = make_pipeline(
        StandardScaler(),
        KMeans(n_clusters=3, n_init=5, random_state=438),
    ).fit(blobs)
    assert pipeline.predict(blobs).shape == (60,)

    # Fewer distinct points than n_clusters still terminates cleanly without NaNs.
    repeated = np.array([[0.0, 0.0], [0.0, 0.0], [5.0, 5.0], [5.0, 5.0]])
    dup_fit = KMeans(n_clusters=3, n_init=3, random_state=438).fit(repeated)
    assert np.isfinite(dup_fit.cluster_centers_).all()
    assert dup_fit.inertia_ == pytest.approx(0.0, abs=1e-12)


def test_kmeans_empty_cluster_reassignment_never_steals_singleton(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Construct points where initial centroids leave cluster 2 empty and the
    # globally farthest point belongs to singleton cluster 1 at (100, 0).
    # Without the singleton-donor guard, stealing (100, 0) empties cluster 1.
    x = np.array([[0.0, 0.0], [0.1, 0.0], [0.2, 0.0], [100.0, 0.0]])
    forced_centers = np.array([[0.1, 0.0], [90.0, 0.0], [500.0, 0.0]])
    monkeypatch.setattr(
        KMeans,
        "_kmeans_plus_plus_init",
        staticmethod(lambda *_args: forced_centers.copy()),
    )
    import warnings

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = KMeans(n_clusters=3, n_init=1, max_iter=10, random_state=42).fit(x)
    assert not any(issubclass(w.category, RuntimeWarning) for w in caught)
    assert np.isfinite(model.cluster_centers_).all()
    assert np.isfinite(model.inertia_)


def test_kmeans_matches_sklearn_reference_on_standardized_share_features() -> None:
    # Simulate 6 standardized pre-outcome share-style features with 3 regimes.
    # Student KMeans uses NumPy default_rng k-means++ seeding and raw squared
    # Frobenius shift tolerance, whereas sklearn scales tol by mean feature
    # variance; on well-separated standardized blobs both reach the same optimum.
    rng = np.random.default_rng(2025)
    raw = np.vstack(
        [
            rng.normal(
                loc=[40.0, 35.0, 20.0, 5.0, 60.0, 12.0], scale=2.5, size=(25, 6)
            ),
            rng.normal(
                loc=[15.0, 25.0, 50.0, 10.0, 45.0, 25.0], scale=2.5, size=(25, 6)
            ),
            rng.normal(loc=[65.0, 20.0, 10.0, 5.0, 80.0, 6.0], scale=2.5, size=(25, 6)),
        ]
    )
    scaled = StandardScaler().fit_transform(raw)

    student = KMeans(n_clusters=3, max_iter=300, tol=1e-6, n_init=10, random_state=438)
    student.fit(scaled)

    reference = SklearnKMeans(
        n_clusters=3, max_iter=300, tol=1e-6, n_init=10, random_state=438
    ).fit(scaled)

    assert adjusted_rand_score(reference.labels_, student.labels_) == pytest.approx(1.0)
    assert student.inertia_ == pytest.approx(reference.inertia_, rel=1e-6, abs=1e-6)

    student_sorted = student.cluster_centers_[
        np.argsort(student.cluster_centers_[:, 0])
    ]
    ref_sorted = reference.cluster_centers_[
        np.argsort(reference.cluster_centers_[:, 0])
    ]
    np.testing.assert_allclose(student_sorted, ref_sorted, atol=1e-6)


def test_dbscan_analytic_core_border_noise_and_validation() -> None:
    assert "dbscan" in registered_student_algorithms()
    est = create_student_algorithm("dbscan", eps=1.1, min_samples=3)
    assert isinstance(est, DBSCAN)
    assert clone(est).eps == pytest.approx(1.1)

    # Cluster 0: (0,0) and (1,0) core points (>= 3 neighbors within eps=1.1)
    # Border points: (0,1) [dist((0,1),(1,0))=sqrt(2)>1.1] and (1.9,0)
    # Noise: (10, 10) isolated outlier -> label -1
    points = np.array(
        [
            [0.0, 0.0],
            [0.0, 1.0],
            [1.0, 0.0],
            [1.9, 0.0],
            [10.0, 10.0],
        ]
    )
    labels = est.fit_predict(points)
    np.testing.assert_array_equal(labels, [0, 0, 0, 0, -1])
    np.testing.assert_array_equal(est.core_sample_indices_, [0, 2])
    assert est.components_.shape == (2, 2)

    with pytest.raises(ValueError, match="eps"):
        DBSCAN(eps=0.0)
    with pytest.raises(ValueError, match="min_samples"):
        DBSCAN(min_samples=0)
    with pytest.raises(ValueError, match="metric"):
        DBSCAN(metric="cosine")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="finite"):
        DBSCAN().fit([[0.0, np.nan], [1.0, 2.0]])
    with pytest.raises(ValueError):
        DBSCAN().fit([1.0, 2.0])

    # Single-row input and all-noise input run cleanly.
    single = DBSCAN(eps=0.5, min_samples=2).fit([[1.0, 2.0]])
    np.testing.assert_array_equal(single.labels_, [-1])
    assert single.core_sample_indices_.size == 0

    sparse = DBSCAN(eps=0.5, min_samples=3).fit([[0.0, 0.0], [5.0, 5.0], [10.0, 10.0]])
    np.testing.assert_array_equal(sparse.labels_, [-1, -1, -1])


def test_dbscan_separates_moons_and_matches_sklearn() -> None:
    x_moons, y_moons = make_moons(n_samples=120, noise=0.06, random_state=438)
    student_db = DBSCAN(eps=0.25, min_samples=5, metric="euclidean").fit(x_moons)
    sk_db = SklearnDBSCAN(eps=0.25, min_samples=5, metric="euclidean").fit(x_moons)

    np.testing.assert_array_equal(student_db.labels_, sk_db.labels_)
    np.testing.assert_array_equal(
        student_db.core_sample_indices_, sk_db.core_sample_indices_
    )
    assert adjusted_rand_score(y_moons, student_db.labels_) >= 0.90

    student_l1 = DBSCAN(eps=0.30, min_samples=5, metric="manhattan").fit(x_moons)
    sk_l1 = SklearnDBSCAN(eps=0.30, min_samples=5, metric="manhattan").fit(x_moons)
    np.testing.assert_array_equal(student_l1.labels_, sk_l1.labels_)
