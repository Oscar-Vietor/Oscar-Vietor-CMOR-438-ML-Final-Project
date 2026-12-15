"""Pure-NumPy linear Support Vector Machine (SVM) classifier.

This module provides :class:`LinearSVM`, a student-authored maximum-margin
binary classifier trained via subgradient descent on the L2-regularized hinge
objective (zero ``scikit-learn`` or external ML library imports), aligned with
``docs/PRODUCT_CONTRACT.md``.
"""

from __future__ import annotations

from typing import Self

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from dsm_project.algorithms.student._base import _StudentClassifierMixin


class LinearSVM(_StudentClassifierMixin):
    """Fit a binary linear Support Vector Machine via subgradient descent.

    Minimizes the L2-regularized hinge-loss objective over design matrix
    :math:`X \\in \\mathbb{R}^{n \\times p}` and signed binary targets
    :math:`\\tilde{y} \\in \\{-1, +1\\}^n` (mapped from sorted ``classes_``):

    .. math::

        J(w, b) = \\frac{1}{n} \\sum_{i=1}^{n}
        \\max\\bigl(0,\\; 1 - \\tilde{y}_i (x_i^\\top w + b)\\bigr)
        + \\frac{1}{2 C n} \\lVert w \\rVert_2^2

    where :math:`C > 0` controls inverse regularization strength and the scalar
    intercept :math:`b` is unpenalized when ``fit_intercept=True`` (or fixed to
    ``0.0`` when ``fit_intercept=False``). Updates use a decaying step-size
    schedule :math:`\\eta_t = \\text{learning\\_rate} / \\sqrt{t}` at epoch
    :math:`t \\ge 1`.

    Parameters
    ----------
    C
        Positive finite inverse L2 regularization strength (:math:`C > 0`).
    learning_rate
        Positive finite initial step size for full-batch subgradient updates,
        decayed at each epoch :math:`t` as ``learning_rate / sqrt(t)``.
    max_iter
        Positive maximum number of subgradient epochs.
    fit_intercept
        Whether to learn an unpenalized scalar intercept :math:`b`.
    tol
        Nonnegative finite stopping tolerance; training stops once consecutive
        objective differences remain ``<= tol`` for 5 consecutive epochs after
        step 50.
    random_state
        Optional nonnegative integer seed validated for API consistency.

    Attributes
    ----------
    classes_ : numpy.ndarray of shape (2,)
        Sorted unique binary class labels learned during :meth:`fit`.
    coef_ : numpy.ndarray of shape (1, n_features_in_)
        Estimated separating hyperplane weights :math:`\\hat{w}`.
    intercept_ : numpy.ndarray of shape (1,)
        Estimated scalar intercept :math:`\\hat{b}`.
    support_mask_ : numpy.ndarray of shape (n_samples_fit_,)
        Boolean mask marking margin-active training points
        (:math:`\\tilde{y}_i (x_i^\\top \\hat{w} + \\hat{b}) \\le 1 + 10^{-8}`).
    loss_history_ : list[float]
        Regularized hinge objective recorded at each subgradient epoch.
    n_features_in_ : int
        Number of input features validated during :meth:`fit`.
    n_samples_fit_ : int
        Number of training rows observed during :meth:`fit`.
    """

    def __init__(
        self,
        C: float = 1.0,
        *,
        learning_rate: float = 0.05,
        max_iter: int = 2_000,
        fit_intercept: bool = True,
        tol: float = 1e-7,
        random_state: int | None = None,
    ) -> None:
        self._validate_hyperparameters(
            C=C,
            learning_rate=learning_rate,
            max_iter=max_iter,
            fit_intercept=fit_intercept,
            tol=tol,
            random_state=random_state,
        )
        self.C = float(C)
        self.learning_rate = float(learning_rate)
        self.max_iter = int(max_iter)
        self.fit_intercept = bool(fit_intercept)
        self.tol = float(tol)
        self.random_state = None if random_state is None else int(random_state)

    @staticmethod
    def _validate_hyperparameters(
        *,
        C: object,
        learning_rate: object,
        max_iter: object,
        fit_intercept: object,
        tol: object,
        random_state: object,
    ) -> None:
        """Validate constructor and fit-time hyperparameter invariants."""
        if isinstance(C, bool) or not isinstance(C, (int, float, np.number)):
            raise ValueError("C must be a finite positive real number")
        c_val = float(C)
        if not np.isfinite(c_val) or c_val <= 0.0:
            raise ValueError("C must be finite and strictly positive")

        if isinstance(learning_rate, bool) or not isinstance(
            learning_rate, (int, float, np.number)
        ):
            raise ValueError("learning_rate must be a finite positive real number")
        lr_val = float(learning_rate)
        if not np.isfinite(lr_val) or lr_val <= 0.0:
            raise ValueError("learning_rate must be finite and strictly positive")

        if (
            isinstance(max_iter, bool)
            or not isinstance(max_iter, (int, np.integer))
            or int(max_iter) <= 0
        ):
            raise ValueError("max_iter must be a positive integer")

        if not isinstance(fit_intercept, (bool, np.bool_)):
            raise ValueError("fit_intercept must be a boolean")

        if isinstance(tol, bool) or not isinstance(tol, (int, float, np.number)):
            raise ValueError("tol must be a finite nonnegative real number")
        tol_val = float(tol)
        if not np.isfinite(tol_val) or tol_val < 0.0:
            raise ValueError("tol must be finite and nonnegative")

        if random_state is not None and (
            isinstance(random_state, bool)
            or not isinstance(random_state, (int, np.integer))
            or int(random_state) < 0
        ):
            raise ValueError("random_state must be None or a nonnegative integer")

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        """Fit the binary linear SVM via L2-regularized hinge subgradient descent."""
        self._validate_hyperparameters(
            C=self.C,
            learning_rate=self.learning_rate,
            max_iter=self.max_iter,
            fit_intercept=self.fit_intercept,
            tol=self.tol,
            random_state=self.random_state,
        )
        array = self._validate_features(features)
        target_array = np.asarray(targets)
        if target_array.shape != (array.shape[0],):
            raise ValueError("targets must contain one label per observation")
        if pd.isna(target_array).any():
            raise ValueError("targets may not contain missing values")

        classes = np.unique(target_array)
        if len(classes) != 2:
            raise ValueError(
                "LinearSVM requires a binary target with exactly 2 classes"
            )
        y_signed = np.where(target_array == classes[1], 1.0, -1.0)

        n_samples, n_features = array.shape
        reg_strength = 1.0 / (float(self.C) * float(n_samples))
        weights = np.zeros(n_features, dtype=float)
        bias = 0.0
        loss_history: list[float] = []
        consecutive_small = 0

        for step in range(1, int(self.max_iter) + 1):
            step_size = float(self.learning_rate) / np.sqrt(float(step))
            scores = array @ weights + bias
            active = (y_signed * scores) < 1.0

            w_grad = reg_strength * weights
            b_grad = 0.0
            if np.any(active):
                w_grad = w_grad - (array[active].T @ y_signed[active]) / float(
                    n_samples
                )
                if self.fit_intercept:
                    b_grad = -float(np.sum(y_signed[active])) / float(n_samples)

            weights = weights - step_size * w_grad
            if self.fit_intercept:
                bias = bias - step_size * b_grad

            updated_scores = array @ weights + bias
            hinge = np.maximum(0.0, 1.0 - y_signed * updated_scores)
            objective = float(
                np.mean(hinge) + 0.5 * reg_strength * float(weights @ weights)
            )
            loss_history.append(objective)
            if len(loss_history) >= 2 and abs(
                loss_history[-2] - loss_history[-1]
            ) <= float(self.tol):
                consecutive_small += 1
            else:
                consecutive_small = 0
            if step >= 50 and consecutive_small >= 5:
                break

        final_margin = y_signed * (array @ weights + bias)
        self.classes_ = classes
        self.coef_ = weights.reshape(1, -1).copy()
        self.intercept_ = np.array([bias], dtype=float)
        self.support_mask_ = (final_margin <= 1.0 + 1e-8).copy()
        self.loss_history_ = loss_history
        self.n_features_in_ = int(n_features)
        self.n_samples_fit_ = int(n_samples)
        return self

    def decision_function(self, features: ArrayLike) -> NDArray[np.float64]:
        """Return signed margin scores ``X @ coef_.T + intercept_``."""
        if not hasattr(self, "coef_"):
            raise RuntimeError("fit must be called before decision_function or predict")
        array = self._validate_features(features)
        if array.shape[1] != self.n_features_in_:
            raise ValueError(
                f"Expected {self.n_features_in_} features, received {array.shape[1]}"
            )
        return (array @ self.coef_[0] + float(self.intercept_[0])).astype(float)

    def predict(self, features: ArrayLike) -> NDArray[np.generic]:
        """Predict binary class labels in ``classes_`` using sign of decision score."""
        scores = self.decision_function(features)
        return np.asarray(self.classes_[(scores >= 0.0).astype(int)])
