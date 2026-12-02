"""Pure Python and NumPy base utilities for student-authored estimators.

This module implements parameter inspection (``get_params``, ``set_params``),
input validation, and ``score`` helpers without importing ``scikit-learn`` or
any external machine-learning library.
"""

from __future__ import annotations

import inspect
from types import SimpleNamespace
from typing import Any, Self

import numpy as np
from numpy.typing import ArrayLike, NDArray


class _StudentEstimatorBase:
    """Shared parameter and input-validation contract for student estimators."""

    _estimator_type: str | None = None
    _requires_target: bool = True

    def __sklearn_is_fitted__(self) -> bool:
        """Return whether ``fit`` has populated learned state on this instance."""
        return any(
            attr.endswith("_") and not attr.startswith("_") for attr in vars(self)
        )

    def __sklearn_tags__(self) -> SimpleNamespace:
        """Expose lightweight duck-typed tags for ``Pipeline`` compatibility."""
        return SimpleNamespace(
            estimator_type=self._estimator_type,
            requires_fit=True,
            target_tags=SimpleNamespace(
                required=self._requires_target,
                one_d_labels=False,
                two_d_labels=False,
            ),
            input_tags=SimpleNamespace(two_d_array=True),
            classifier_tags=None,
            regressor_tags=None,
        )

    @classmethod
    def _param_names(cls) -> tuple[str, ...]:
        """Return ordered hyperparameter names declared on ``__init__``."""
        signature = inspect.signature(cls.__init__)
        return tuple(
            name
            for name, param in signature.parameters.items()
            if name != "self"
            and param.kind
            not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
        )

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        """Return estimator hyperparameters matching ``__init__`` names."""
        del deep
        return {name: getattr(self, name) for name in self._param_names()}

    def set_params(self, **params: Any) -> Self:
        """Update estimator hyperparameters after validating parameter names."""
        valid = set(self._param_names())
        for key, value in params.items():
            if key not in valid:
                raise ValueError(f"Invalid parameter {key!r} for {type(self).__name__}")
            setattr(self, key, value)
        return self

    @staticmethod
    def _validate_features(features: ArrayLike) -> NDArray[np.float64]:
        """Validate and coerce ``features`` into a finite 2D float64 array."""
        array = np.asarray(features, dtype=float)
        if array.ndim != 2 or array.shape[0] == 0 or array.shape[1] == 0:
            raise ValueError("features must be a nonempty two-dimensional array")
        if not np.isfinite(array).all():
            raise ValueError("features must contain only finite values")
        return array


class _StudentRegressorMixin(_StudentEstimatorBase):
    """Pure NumPy ``score`` (coefficient of determination ``R^2``) mixin."""

    _estimator_type = "regressor"

    def score(self, features: ArrayLike, targets: ArrayLike) -> float:
        """Return the coefficient of determination ``R^2`` on ``(features, y)``."""
        y_true = np.asarray(targets, dtype=float)
        y_pred = self.predict(features)  # type: ignore[attr-defined]
        if y_true.shape != y_pred.shape:
            raise ValueError("targets must contain one value per observation")
        if not np.isfinite(y_true).all():
            raise ValueError("targets must contain only finite values")
        ss_res = float(np.sum((y_true - y_pred) ** 2))
        ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
        if ss_tot == 0.0:
            return 1.0 if ss_res == 0.0 else 0.0
        return 1.0 - (ss_res / ss_tot)


class _StudentClassifierMixin(_StudentEstimatorBase):
    """Pure NumPy ``score`` (mean classification accuracy) mixin."""

    _estimator_type = "classifier"

    def score(self, features: ArrayLike, targets: ArrayLike) -> float:
        """Return mean classification accuracy on ``(features, targets)``."""
        y_true = np.asarray(targets)
        y_pred = self.predict(features)  # type: ignore[attr-defined]
        if y_true.shape != y_pred.shape:
            raise ValueError("targets must contain one label per observation")
        return float(np.mean(y_true == y_pred))


class _StudentClustererMixin(_StudentEstimatorBase):
    """Pure NumPy unsupervised clusterer mixin."""

    _estimator_type = "clusterer"
    _requires_target = False

    def fit_predict(
        self,
        features: ArrayLike,
        targets: ArrayLike | None = None,
    ) -> NDArray[np.int64]:
        """Fit the clusterer on ``features`` and return cluster labels."""
        self.fit(features, targets)  # type: ignore[attr-defined]
        return self.predict(features)  # type: ignore[attr-defined]


class _StudentTransformerMixin(_StudentEstimatorBase):
    """Pure NumPy unsupervised transformer mixin."""

    _estimator_type = "transformer"
    _requires_target = False

    def fit_transform(
        self,
        features: ArrayLike,
        targets: ArrayLike | None = None,
    ) -> NDArray[np.float64]:
        """Fit the transformer on ``features`` and return transformed features."""
        self.fit(features, targets)  # type: ignore[attr-defined]
        return self.transform(features)  # type: ignore[attr-defined]
