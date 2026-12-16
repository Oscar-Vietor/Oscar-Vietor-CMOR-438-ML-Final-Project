"""Unsupervised clustering estimators (``KMeans`` and ``DBSCAN``) in pure NumPy.

This module provides :class:`KMeans` (centroid-based partitioning) and
:class:`DBSCAN` (density-based spatial clustering with noise detection), both
student-authored with zero ``scikit-learn`` or external ML library imports and
aligned with ``docs/PRODUCT_CONTRACT.md`` for unsupervised structure discovery on
strictly non-total, non-leaking feature matrices (such as the 6 pre-outcome
entrant share features of ``bibb_dazubi_modeling_table.csv`` or standardized
labor/apprenticeship ratios).
"""

from __future__ import annotations

from collections import deque
from typing import Literal, Self

import numpy as np
from numpy.typing import ArrayLike, NDArray

from dsm_project.algorithms.student._base import _StudentClustererMixin


class KMeans(_StudentClustererMixin):
    """Partition observations into ``n_clusters`` groups via Lloyd's K-Means.

    Minimizes the within-cluster sum of squared Euclidean distances (inertia)
    over cluster assignments :math:`c_i \\in \\{0, \\dots, K - 1\\}` and
    cluster centroids :math:`\\mu_0, \\dots, \\mu_{K - 1} \\in \\mathbb{R}^p`:

    .. math::

        J(c, \\mu) = \\sum_{i=1}^{n} \\lVert x_i - \\mu_{c_i} \\rVert_2^2

    where each restart initializes centroids via ``k-means++`` seeding
    (sampling the first centroid uniformly at random and each subsequent
    centroid with probability proportional to its squared distance to the
    nearest already-chosen centroid), then alternates:

    1. **Assignment**:
       :math:`c_i \\leftarrow \\arg\\min_{k} \\lVert x_i - \\mu_k \\rVert_2^2`.
    2. **Update**: :math:`\\mu_k \\leftarrow \\frac{1}{|C_k|} \\sum_{i \\in C_k} x_i`
       (with empty clusters reassigned to the observation farthest from its
       currently assigned centroid).

    Iteration stops when the squared Frobenius norm of the centroid update
    :math:`\\lVert \\mu^{(t)} - \\mu^{(t-1)} \\rVert_F^2 \\le \\text{tol}`
    or ``max_iter`` updates have been performed.

    Parameters
    ----------
    n_clusters
        Number of clusters :math:`K \\ge 1` to form.
    max_iter
        Maximum number of Lloyd assignment-update iterations per restart
        (``max_iter >= 1``).
    tol
        Nonnegative finite convergence tolerance on the squared Frobenius norm
        of the centroid shift between consecutive iterations.
    n_init
        Number of independent ``k-means++`` restarts to run (``n_init >= 1``);
        the restart achieving the lowest training inertia is retained.
    random_state
        Optional nonnegative integer seed controlling deterministic
        ``k-means++`` initialization across restarts.

    Attributes
    ----------
    cluster_centers_ : numpy.ndarray of shape (n_clusters, n_features_in_)
        Learned cluster centroids in the input feature space.
    labels_ : numpy.ndarray of shape (n_samples_fit_,)
        Integer cluster index in ``{0, ..., n_clusters - 1}`` assigned to each
        training observation.
    inertia_ : float
        Minimum within-cluster sum of squared distances achieved on the
        training data.
    n_iter_ : int
        Number of Lloyd iterations executed by the winning restart.
    converged_ : bool
        Whether the winning restart satisfied the ``tol`` stopping criterion
        within ``max_iter`` iterations.
    n_features_in_ : int
        Number of input features validated during :meth:`fit`.
    n_samples_fit_ : int
        Number of training rows observed during :meth:`fit`.

    Notes
    -----
    Assumptions and product fit:

    - Euclidean distance is scale-sensitive; wrap ``KMeans`` with a training-only
      ``StandardScaler`` (or fit on standardized/comparable-unit features such
      as the 6 pre-outcome BIBB DAZUBI entrant share features) so high-variance
      columns do not dominate centroid geometry.
    - Exclude identifiers, suppressed/total aggregate rows, and post-outcome
      targets (e.g., ``early_termination_rate_lq_pct``) from ``features`` when
      fitting; hold out group or temporal splits (e.g., ``occupation_name`` or
      later survey years) before any downstream audit so unsupervised fitting
      cannot leak test-split structure.
    - Cluster indices are permutation-invariant; compare partitions across
      seeds or splits with permutation-invariant metrics such as Adjusted Rand
      Index (ARI) or silhouette score.
    """

    def __init__(
        self,
        n_clusters: int = 8,
        *,
        max_iter: int = 300,
        tol: float = 1e-4,
        n_init: int = 10,
        random_state: int | None = None,
    ) -> None:
        self._validate_hyperparameters(
            n_clusters=n_clusters,
            max_iter=max_iter,
            tol=tol,
            n_init=n_init,
            random_state=random_state,
        )
        self.n_clusters = int(n_clusters)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.n_init = int(n_init)
        self.random_state = None if random_state is None else int(random_state)

    @staticmethod
    def _validate_hyperparameters(
        *,
        n_clusters: object,
        max_iter: object,
        tol: object,
        n_init: object,
        random_state: object,
    ) -> None:
        """Validate constructor and ``set_params`` hyperparameter values."""
        if (
            isinstance(n_clusters, bool)
            or not isinstance(n_clusters, (int, np.integer))
            or int(n_clusters) < 1
        ):
            raise ValueError("n_clusters must be an integer >= 1")
        if (
            isinstance(max_iter, bool)
            or not isinstance(max_iter, (int, np.integer))
            or int(max_iter) < 1
        ):
            raise ValueError("max_iter must be an integer >= 1")
        if isinstance(tol, bool) or not isinstance(tol, (int, float, np.number)):
            raise ValueError("tol must be a finite float >= 0.0")
        tol_float = float(tol)
        if not np.isfinite(tol_float) or tol_float < 0.0:
            raise ValueError("tol must be a finite float >= 0.0")
        if (
            isinstance(n_init, bool)
            or not isinstance(n_init, (int, np.integer))
            or int(n_init) < 1
        ):
            raise ValueError("n_init must be an integer >= 1")
        if random_state is not None and (
            isinstance(random_state, bool)
            or not isinstance(random_state, (int, np.integer))
            or int(random_state) < 0
        ):
            raise ValueError("random_state must be None or a nonnegative integer")

    @staticmethod
    def _squared_distances(
        x: NDArray[np.float64],
        centers: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Compute exact squared Euclidean distances ``||x_i - mu_k||_2^2``."""
        diff = x[:, None, :] - centers[None, :, :]
        return np.einsum("nkp,nkp->nk", diff, diff)

    @staticmethod
    def _kmeans_plus_plus_init(
        x: NDArray[np.float64],
        n_clusters: int,
        rng: np.random.Generator,
    ) -> NDArray[np.float64]:
        """Initialize ``n_clusters`` centroids using ``k-means++`` seeding."""
        n_samples = x.shape[0]
        centers = np.empty((n_clusters, x.shape[1]), dtype=np.float64)
        first_idx = int(rng.integers(0, n_samples))
        centers[0] = x[first_idx]
        min_dist_sq = np.sum((x - centers[0]) ** 2, axis=1)

        chosen = {first_idx}
        for k in range(1, n_clusters):
            total_dist_sq = float(np.sum(min_dist_sq))
            if total_dist_sq > 0.0 and np.isfinite(total_dist_sq):
                probs = min_dist_sq / total_dist_sq
                next_idx = int(rng.choice(n_samples, p=probs))
            else:
                remaining = [idx for idx in range(n_samples) if idx not in chosen]
                next_idx = int(rng.choice(remaining))
            chosen.add(next_idx)
            centers[k] = x[next_idx]
            dist_to_new = np.sum((x - centers[k]) ** 2, axis=1)
            min_dist_sq = np.minimum(min_dist_sq, dist_to_new)
        return centers

    def _run_single_init(
        self,
        x: NDArray[np.float64],
        rng: np.random.Generator,
    ) -> tuple[NDArray[np.float64], NDArray[np.int64], float, int, bool]:
        """Execute one ``k-means++`` + Lloyd optimization run."""
        n_clusters = int(self.n_clusters)
        max_iter = int(self.max_iter)
        tol = float(self.tol)
        centers = self._kmeans_plus_plus_init(x, n_clusters, rng)
        converged = False
        n_iter = 0
        labels = np.zeros(x.shape[0], dtype=np.int64)

        for iteration in range(1, max_iter + 1):
            n_iter = iteration
            dists_sq = self._squared_distances(x, centers)
            labels = np.argmin(dists_sq, axis=1).astype(np.int64)

            counts = np.bincount(labels, minlength=n_clusters)
            empty_clusters = np.flatnonzero(counts == 0)
            if empty_clusters.size > 0:
                point_errors = dists_sq[np.arange(x.shape[0]), labels].copy()
                for empty_k in empty_clusters:
                    eligible = counts[labels] > 1
                    candidate_errors = np.where(eligible, point_errors, -np.inf)
                    farthest_idx = int(np.argmax(candidate_errors))
                    old_k = int(labels[farthest_idx])
                    counts[old_k] -= 1
                    counts[empty_k] += 1
                    labels[farthest_idx] = empty_k
                    point_errors[farthest_idx] = -np.inf

            new_centers = np.empty_like(centers)
            for k in range(n_clusters):
                new_centers[k] = np.mean(x[labels == k], axis=0)

            center_shift = float(np.sum((new_centers - centers) ** 2))
            centers = new_centers
            if center_shift <= tol:
                converged = True
                break

        final_dists_sq = self._squared_distances(x, centers)
        labels = np.argmin(final_dists_sq, axis=1).astype(np.int64)
        inertia = float(np.sum(final_dists_sq[np.arange(x.shape[0]), labels]))
        return centers, labels, inertia, n_iter, converged

    def fit(
        self,
        features: ArrayLike,
        targets: ArrayLike | None = None,
    ) -> Self:
        """Fit ``n_clusters`` centroids on ``features`` via Lloyd's K-Means.

        Parameters
        ----------
        features
            Finite two-dimensional training feature matrix of shape
            ``(n_samples, n_features)`` with ``n_samples >= n_clusters``.
        targets
            Ignored optional argument retained for ``Pipeline`` compatibility.

        Returns
        -------
        self
            Fitted :class:`KMeans` instance.

        Raises
        ------
        ValueError
            If hyperparameters are invalid, ``features`` is empty/non-2D/non-finite,
            or ``n_samples < n_clusters``.
        """
        del targets
        self._validate_hyperparameters(
            n_clusters=self.n_clusters,
            max_iter=self.max_iter,
            tol=self.tol,
            n_init=self.n_init,
            random_state=self.random_state,
        )
        x = self._validate_features(features)
        n_clusters = int(self.n_clusters)
        n_init = int(self.n_init)
        seed = None if self.random_state is None else int(self.random_state)
        if x.shape[0] < n_clusters:
            raise ValueError(
                f"n_samples={x.shape[0]} must be >= n_clusters={n_clusters}"
            )

        rng = np.random.default_rng(seed)
        best_inertia = np.inf
        best_centers: NDArray[np.float64] | None = None
        best_labels: NDArray[np.int64] | None = None
        best_n_iter = 0
        best_converged = False

        for _ in range(n_init):
            run_seed = int(rng.integers(0, 2**32 - 1))
            run_rng = np.random.default_rng(run_seed)
            centers, labels, inertia, n_iter, converged = self._run_single_init(
                x, run_rng
            )
            if inertia < best_inertia:
                best_inertia = inertia
                best_centers = centers
                best_labels = labels
                best_n_iter = n_iter
                best_converged = converged

        assert best_centers is not None and best_labels is not None
        self.cluster_centers_ = best_centers
        self.labels_ = best_labels
        self.inertia_ = float(best_inertia)
        self.n_iter_ = int(best_n_iter)
        self.converged_ = bool(best_converged)
        self.n_features_in_ = int(x.shape[1])
        self.n_samples_fit_ = int(x.shape[0])
        return self

    def _require_fitted(self, features: ArrayLike) -> NDArray[np.float64]:
        """Validate fitted state and feature dimensionality for inference."""
        if not hasattr(self, "cluster_centers_"):
            raise RuntimeError("fit must be called before predict, transform, or score")
        x = self._validate_features(features)
        if x.shape[1] != self.n_features_in_:
            raise ValueError(
                f"Expected {self.n_features_in_} features, received {x.shape[1]}"
            )
        return x

    def predict(self, features: ArrayLike) -> NDArray[np.int64]:
        """Assign each observation in ``features`` to its nearest centroid."""
        x = self._require_fitted(features)
        dists_sq = self._squared_distances(x, self.cluster_centers_)
        return np.argmin(dists_sq, axis=1).astype(np.int64)

    def fit_predict(
        self,
        features: ArrayLike,
        targets: ArrayLike | None = None,
    ) -> NDArray[np.int64]:
        """Fit ``KMeans`` on ``features`` and return training cluster labels."""
        self.fit(features, targets)
        return self.labels_.copy()

    def transform(self, features: ArrayLike) -> NDArray[np.float64]:
        """Return Euclidean distances from ``features`` to each cluster center."""
        x = self._require_fitted(features)
        dists_sq = self._squared_distances(x, self.cluster_centers_)
        return np.sqrt(dists_sq)

    def score(
        self,
        features: ArrayLike,
        targets: ArrayLike | None = None,
    ) -> float:
        """Return negative inertia (opposite of K-Means objective) on ``features``."""
        del targets
        x = self._require_fitted(features)
        dists_sq = self._squared_distances(x, self.cluster_centers_)
        return float(-np.sum(np.min(dists_sq, axis=1)))


class DBSCAN(_StudentClustererMixin):
    """Density-Based Spatial Clustering of Applications with Noise (DBSCAN).

    Groups density-connected observations into clusters and marks low-density
    outliers as noise (label ``-1``) without assuming spherical centroids or
    requiring the number of clusters in advance (CMOR 438 Chapter 20).

    A point :math:`x_i` is a **core sample** if at least ``min_samples``
    observations (including :math:`x_i` itself) lie within radius ``eps`` under
    ``metric``. Non-core points within ``eps`` of a core sample become
    **border points**; all remaining observations are labeled ``-1``.

    Parameters
    ----------
    eps
        Positive neighborhood radius (``> 0.0``).
    min_samples
        Minimum number of observations in an ``eps``-neighborhood (including
        the query point) for a point to qualify as a core sample (``>= 1``).
    metric
        Pairwise distance metric: ``"euclidean"`` (L2) or ``"manhattan"`` (L1).

    Attributes
    ----------
    labels_ : numpy.ndarray of shape (n_samples_fit_,)
        Cluster labels in ``{0, 1, ...}`` for clustered observations and
        ``-1`` for noise points.
    core_sample_indices_ : numpy.ndarray of shape (n_core,)
        Sorted integer indices of core samples in the training matrix.
    components_ : numpy.ndarray of shape (n_core, n_features_in_)
        Copy of each core sample found during :meth:`fit`.
    n_features_in_ : int
        Number of input features validated during :meth:`fit`.
    n_samples_fit_ : int
        Number of training rows observed during :meth:`fit`.
    """

    def __init__(
        self,
        eps: float = 0.5,
        min_samples: int = 5,
        metric: Literal["euclidean", "manhattan"] = "euclidean",
    ) -> None:
        self._validate_hyperparameters(
            eps=eps,
            min_samples=min_samples,
            metric=metric,
        )
        self.eps = float(eps)
        self.min_samples = int(min_samples)
        self.metric = metric

    @staticmethod
    def _validate_hyperparameters(
        *,
        eps: object,
        min_samples: object,
        metric: object,
    ) -> None:
        """Validate constructor and fit-time DBSCAN hyperparameters."""
        if (
            isinstance(eps, bool)
            or not isinstance(eps, (int, float, np.number))
            or not np.isfinite(eps)
            or eps <= 0.0
        ):
            raise ValueError("eps must be finite and > 0.0")
        if (
            isinstance(min_samples, bool)
            or not isinstance(min_samples, (int, np.integer))
            or int(min_samples) < 1
        ):
            raise ValueError("min_samples must be an integer >= 1")
        if metric not in ("euclidean", "manhattan"):
            raise ValueError("metric must be 'euclidean' or 'manhattan'")

    def _pairwise_distances(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        """Compute exact ``(n, n)`` pairwise distance matrix under ``metric``."""
        diff = x[:, None, :] - x[None, :, :]
        if self.metric == "euclidean":
            return np.sqrt(np.sum(diff * diff, axis=2))
        return np.sum(np.abs(diff), axis=2)

    def fit(self, features: ArrayLike, targets: ArrayLike | None = None) -> Self:
        """Identify core samples and expand density-reachable clusters."""
        del targets
        self._validate_hyperparameters(
            eps=self.eps,
            min_samples=self.min_samples,
            metric=self.metric,
        )
        x = self._validate_features(features)
        n_samples, n_features = x.shape

        distances = self._pairwise_distances(x)
        adjacency = distances <= self.eps
        neighbors: list[NDArray[np.int64]] = [
            np.flatnonzero(adjacency[i]).astype(np.int64) for i in range(n_samples)
        ]
        is_core = np.array(
            [len(nbrs) >= self.min_samples for nbrs in neighbors], dtype=bool
        )

        labels = np.full(n_samples, -1, dtype=np.int64)
        visited = np.zeros(n_samples, dtype=bool)
        cluster_id = 0

        for idx in range(n_samples):
            if visited[idx] or not is_core[idx]:
                continue
            visited[idx] = True
            labels[idx] = cluster_id
            queue: deque[int] = deque(int(n) for n in neighbors[idx] if int(n) != idx)
            while queue:
                curr = queue.popleft()
                if labels[curr] == -1:
                    labels[curr] = cluster_id
                if visited[curr]:
                    continue
                visited[curr] = True
                if is_core[curr]:
                    for nxt in neighbors[curr]:
                        nxt_i = int(nxt)
                        if not visited[nxt_i]:
                            queue.append(nxt_i)
            cluster_id += 1

        core_indices = np.flatnonzero(is_core).astype(np.int64)
        self.labels_ = labels
        self.core_sample_indices_ = core_indices
        self.components_ = x[core_indices].copy()
        self.n_features_in_ = int(n_features)
        self.n_samples_fit_ = int(n_samples)
        return self

    def fit_predict(
        self,
        features: ArrayLike,
        targets: ArrayLike | None = None,
    ) -> NDArray[np.int64]:
        """Fit ``DBSCAN`` on ``features`` and return cluster labels."""
        self.fit(features, targets)
        return self.labels_.copy()
