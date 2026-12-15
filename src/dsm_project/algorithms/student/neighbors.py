"""Pure-NumPy k-Nearest Neighbors estimators for classification and regression.

This module provides :class:`KNNClassifier` and :class:`KNNRegressor` without
importing ``scikit-learn`` or any external machine-learning library.
"""

from __future__ import annotations

from typing import Literal, Self

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from dsm_project.algorithms.student._base import (
    _StudentClassifierMixin,
    _StudentEstimatorBase,
    _StudentRegressorMixin,
)


class _KNNBase(_StudentEstimatorBase):
    """Shared hyperparameter validation and distance computation for k-NN."""

    def __init__(
        self,
        n_neighbors: int = 5,
        weights: Literal["uniform", "distance"] = "uniform",
        metric: Literal["euclidean", "manhattan"] = "euclidean",
    ) -> None:
        self._validate_hyperparameters(
            n_neighbors=n_neighbors,
            weights=weights,
            metric=metric,
        )
        self.n_neighbors = int(n_neighbors)
        self.weights = weights
        self.metric = metric

    @staticmethod
    def _validate_hyperparameters(
        *,
        n_neighbors: object,
        weights: object,
        metric: object,
    ) -> None:
        """Validate constructor and fit-time k-NN hyperparameters."""
        if (
            isinstance(n_neighbors, bool)
            or not isinstance(n_neighbors, (int, np.integer))
            or int(n_neighbors) < 1
        ):
            raise ValueError("n_neighbors must be a positive integer")
        if weights not in ("uniform", "distance"):
            raise ValueError("weights must be 'uniform' or 'distance'")
        if metric not in ("euclidean", "manhattan"):
            raise ValueError("metric must be 'euclidean' or 'manhattan'")

    def _compute_distances(self, query: NDArray[np.float64]) -> NDArray[np.float64]:
        """Compute pairwise distances from ``query`` rows to ``X_train_``."""
        diff = query[:, None, :] - self.X_train_[None, :, :]  # type: ignore[attr-defined]
        if self.metric == "euclidean":
            return np.sqrt(np.sum(diff * diff, axis=2))
        return np.sum(np.abs(diff), axis=2)

    def _neighbor_indices_and_weights(
        self,
        query: NDArray[np.float64],
    ) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
        """Return nearest-neighbor indices and normalized weights per query row."""
        distances = self._compute_distances(query)
        order = np.argsort(distances, axis=1, kind="stable")[:, : self.n_neighbors]
        if self.weights == "uniform":
            weights = np.full(
                (query.shape[0], self.n_neighbors),
                1.0 / self.n_neighbors,
                dtype=float,
            )
            return order, weights

        k_dists = np.take_along_axis(distances, order, axis=1)
        weights = np.empty_like(k_dists, dtype=float)
        for row_idx in range(k_dists.shape[0]):
            row_d = k_dists[row_idx]
            zero_mask = row_d == 0.0
            w = zero_mask.astype(float) if np.any(zero_mask) else 1.0 / row_d
            weights[row_idx] = w / np.sum(w)
        return order, weights


class KNNClassifier(_StudentClassifierMixin, _KNNBase):
    """k-Nearest Neighbors classifier using pure NumPy.

    Parameters
    ----------
    n_neighbors
        Number of nearest training neighbors to query (``>= 1``).
    weights
        Weighting scheme: ``"uniform"`` gives equal weight to each neighbor;
        ``"distance"`` weights by inverse distance (exact matches receive
        unit weight).
    metric
        Distance metric: ``"euclidean"`` (L2) or ``"manhattan"`` (L1).

    Attributes
    ----------
    classes_ : numpy.ndarray of shape (n_classes_,)
        Sorted unique class labels observed during :meth:`fit`.
    n_classes_ : int
        Number of distinct classes observed during :meth:`fit`.
    X_train_ : numpy.ndarray of shape (n_samples, n_features_in_)
        Validated training feature matrix retained for lazy inference.
    y_train_ : numpy.ndarray of shape (n_samples,)
        Integer-encoded training labels indexed into ``classes_``.
    n_features_in_ : int
        Number of input features validated during :meth:`fit`.
    """

    def __init__(
        self,
        n_neighbors: int = 5,
        weights: Literal["uniform", "distance"] = "uniform",
        metric: Literal["euclidean", "manhattan"] = "euclidean",
    ) -> None:
        super().__init__(n_neighbors=n_neighbors, weights=weights, metric=metric)

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        """Store validated training observations and class vocabulary.

        Parameters
        ----------
        features
            Two-dimensional training feature matrix.
        targets
            One-dimensional class label vector matching ``features.shape[0]``.

        Returns
        -------
        KNNClassifier
            Fitted estimator instance.
        """
        self._validate_hyperparameters(
            n_neighbors=self.n_neighbors,
            weights=self.weights,
            metric=self.metric,
        )
        array = self._validate_features(features)
        y_raw = np.asarray(targets)
        if y_raw.ndim != 1 or y_raw.shape[0] != array.shape[0]:
            raise ValueError("targets must contain one label per observation")
        if pd.isna(y_raw).any():
            raise ValueError("targets must not contain missing values")
        if np.issubdtype(y_raw.dtype, np.floating) and not np.isfinite(y_raw).all():
            raise ValueError("targets must not contain missing or non-finite values")
        if self.n_neighbors > array.shape[0]:
            raise ValueError("n_neighbors cannot exceed the number of training samples")

        classes, y_encoded = np.unique(y_raw, return_inverse=True)
        self.classes_ = classes
        self.n_classes_ = int(classes.shape[0])
        self.X_train_ = array
        self.y_train_ = np.asarray(y_encoded, dtype=np.int64)
        self.n_features_in_ = int(array.shape[1])
        return self

    def predict_proba(self, features: ArrayLike) -> NDArray[np.float64]:
        """Predict class probabilities from k-nearest training neighbors.

        Parameters
        ----------
        features
            Two-dimensional query matrix with ``n_features_in_`` columns.

        Returns
        -------
        numpy.ndarray of shape (n_samples, n_classes_)
            Row-stochastic class probabilities ordered by ``classes_``.
        """
        if not hasattr(self, "X_train_"):
            raise RuntimeError("fit must be called before predict")
        self._validate_hyperparameters(
            n_neighbors=self.n_neighbors,
            weights=self.weights,
            metric=self.metric,
        )
        array = self._validate_features(features)
        if array.shape[1] != self.n_features_in_:
            raise ValueError("features have the wrong shape for this fitted model")
        if self.n_neighbors > self.X_train_.shape[0]:
            raise ValueError("n_neighbors cannot exceed the number of training samples")

        indices, weights = self._neighbor_indices_and_weights(array)
        neighbor_classes = self.y_train_[indices]
        proba = np.zeros((array.shape[0], self.n_classes_), dtype=float)
        for cls_idx in range(self.n_classes_):
            mask = (neighbor_classes == cls_idx).astype(float)
            proba[:, cls_idx] = np.sum(mask * weights, axis=1)
        return proba

    def predict(self, features: ArrayLike) -> NDArray[np.generic]:
        """Predict class labels using deterministic lowest-class tie-breaking."""
        proba = self.predict_proba(features)
        return np.asarray(self.classes_[np.argmax(proba, axis=1)])


class KNNRegressor(_StudentRegressorMixin, _KNNBase):
    """k-Nearest Neighbors regressor using pure NumPy.

    Parameters
    ----------
    n_neighbors
        Number of nearest training neighbors to query (``>= 1``).
    weights
        Weighting scheme: ``"uniform"`` or ``"distance"``.
    metric
        Distance metric: ``"euclidean"`` (L2) or ``"manhattan"`` (L1).

    Attributes
    ----------
    X_train_ : numpy.ndarray of shape (n_samples, n_features_in_)
        Validated training feature matrix retained for lazy inference.
    y_train_ : numpy.ndarray of shape (n_samples,)
        Finite float64 training target vector.
    n_features_in_ : int
        Number of input features validated during :meth:`fit`.
    """

    def __init__(
        self,
        n_neighbors: int = 5,
        weights: Literal["uniform", "distance"] = "uniform",
        metric: Literal["euclidean", "manhattan"] = "euclidean",
    ) -> None:
        super().__init__(n_neighbors=n_neighbors, weights=weights, metric=metric)

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        """Store validated training observations and continuous targets."""
        self._validate_hyperparameters(
            n_neighbors=self.n_neighbors,
            weights=self.weights,
            metric=self.metric,
        )
        array = self._validate_features(features)
        y = np.asarray(targets, dtype=float)
        if y.ndim != 1 or y.shape[0] != array.shape[0]:
            raise ValueError("targets must contain one value per observation")
        if not np.isfinite(y).all():
            raise ValueError("targets must contain only finite values")
        if self.n_neighbors > array.shape[0]:
            raise ValueError("n_neighbors cannot exceed the number of training samples")

        self.X_train_ = array
        self.y_train_ = y
        self.n_features_in_ = int(array.shape[1])
        return self

    def predict(self, features: ArrayLike) -> NDArray[np.float64]:
        """Predict continuous targets as weighted averages of k-nearest neighbors."""
        if not hasattr(self, "X_train_"):
            raise RuntimeError("fit must be called before predict")
        self._validate_hyperparameters(
            n_neighbors=self.n_neighbors,
            weights=self.weights,
            metric=self.metric,
        )
        array = self._validate_features(features)
        if array.shape[1] != self.n_features_in_:
            raise ValueError("features have the wrong shape for this fitted model")
        if self.n_neighbors > self.X_train_.shape[0]:
            raise ValueError("n_neighbors cannot exceed the number of training samples")

        indices, weights = self._neighbor_indices_and_weights(array)
        neighbor_targets = self.y_train_[indices]
        return np.sum(neighbor_targets * weights, axis=1)
