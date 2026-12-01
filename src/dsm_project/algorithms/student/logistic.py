"""L2-regularized binary logistic regression classifier trained via damped Newton/IRLS.

This module provides :class:`LogisticClassifier`, the project's student-authored
probabilistic linear classifier for the classification track in
``docs/PRODUCT_CONTRACT.md`` (including classifying the BIBB DAZUBI 2025
elevated premature-dissolution risk tier ``high_dissolution_risk`` derived
strictly on training-split quantiles without target leakage).
"""

from __future__ import annotations

from typing import Self

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, ClassifierMixin


def _stable_sigmoid(logits: NDArray[np.float64]) -> NDArray[np.float64]:
    """Evaluate ``1 / (1 + exp(-z))`` without floating-point overflow."""
    positive = logits >= 0.0
    probs = np.empty_like(logits, dtype=float)
    probs[positive] = 1.0 / (1.0 + np.exp(-logits[positive]))
    exp_neg = np.exp(logits[~positive])
    probs[~positive] = exp_neg / (1.0 + exp_neg)
    return probs


class LogisticClassifier(ClassifierMixin, BaseEstimator):
    """Fit an L2-regularized binary logistic model via damped Newton (IRLS).

    Minimizes the strictly convex penalized Bernoulli negative log-likelihood
    over design matrix :math:`X \\in \\mathbb{R}^{n \\times p}` and binary
    targets :math:`y \\in \\{0, 1\\}^n` (mapped from sorted ``classes_``):

    .. math::

        J(w, b) = \\sum_{i=1}^{n}
        \\left(\\log\\bigl(1 + e^{z_i}\\bigr) - y_i z_i\\right)
        + \\frac{1}{2C} \\lVert w \\rVert_2^2,
        \\qquad z_i = x_i^\\top w + b

    where :math:`C > 0` controls inverse L2 regularization strength and the
    scalar intercept :math:`b` is unpenalized when ``fit_intercept=True`` (or
    fixed at ``0.0`` when ``fit_intercept=False``). Parameters are optimized
    from zero initialization using exact Newton-Raphson / IRLS steps on the
    exact regularized Hessian with Armijo backtracking line search until the
    gradient infinity-norm reaches ``tolerance``.

    Parameters
    ----------
    C
        Positive finite inverse L2 regularization strength (:math:`C > 0`).
        Smaller values impose stronger weight shrinkage toward zero.
    fit_intercept
        Whether to learn an unpenalized scalar intercept :math:`b`.
    threshold
        Decision boundary applied to :math:`P(y = \\text{classes\\_}[1] \\mid x)`
        in :meth:`predict`, strictly inside ``(0.0, 1.0)``.
    max_iterations
        Positive maximum number of Newton/IRLS parameter updates.
    tolerance
        Nonnegative infinity-norm stopping tolerance on the objective gradient.

    Attributes
    ----------
    classes_ : numpy.ndarray of shape (2,)
        Sorted unique binary class labels learned during :meth:`fit`.
    coef_ : numpy.ndarray of shape (1, n_features_in_)
        Estimated log-odds weight vector :math:`\\hat{w}` for ``classes_[1]``.
    intercept_ : numpy.ndarray of shape (1,)
        Estimated scalar intercept :math:`\\hat{b}` (``[0.0]`` when
        ``fit_intercept=False``).
    n_features_in_ : int
        Number of input features validated during :meth:`fit`.
    n_samples_fit_ : int
        Number of training rows observed during :meth:`fit`.
    n_iter_ : int
        Number of Newton/IRLS updates performed.
    converged_ : bool
        Whether gradient infinity-norm fell at or below ``tolerance``.
    loss_history_ : numpy.ndarray
        Monotonically non-increasing penalized log-loss values recorded across
        iterations.

    Notes
    -----
    Assumptions and product fit:

    - Predictors are finite numeric features preferably standardized inside a
      ``Pipeline`` (``StandardScaler``) so the isotropic L2 penalty applies
      uniformly across heterogeneous units and protects conditioning.
    - Maps directly to the ``Logistic regression (Primary baseline)`` entry of
      ``docs/PRODUCT_CONTRACT.md`` and the BIBB ``high_dissolution_risk`` task,
      where the binary risk threshold is computed strictly inside the training
      split and ``threshold`` enables cost-sensitive recall/precision tuning.
    - Failure conditions: raises ``ValueError`` on invalid hyperparameters,
      empty/non-2D/non-finite inputs, target length mismatches, missing target
      values, or targets with fewer/more than 2 distinct classes; raises
      ``RuntimeError`` if inference methods are called before :meth:`fit`.
    """

    def __init__(
        self,
        C: float = 1.0,
        *,
        fit_intercept: bool = True,
        threshold: float = 0.5,
        max_iterations: int = 200,
        tolerance: float = 1e-8,
    ) -> None:
        self._validate_hyperparameters(
            C=C,
            fit_intercept=fit_intercept,
            threshold=threshold,
            max_iterations=max_iterations,
            tolerance=tolerance,
        )
        self.C = float(C)
        self.fit_intercept = bool(fit_intercept)
        self.threshold = float(threshold)
        self.max_iterations = int(max_iterations)
        self.tolerance = float(tolerance)

    @staticmethod
    def _validate_hyperparameters(
        *,
        C: object,
        fit_intercept: object,
        threshold: object,
        max_iterations: object,
        tolerance: object,
    ) -> None:
        """Validate constructor and fit-time hyperparameter invariants."""
        if isinstance(C, bool) or not isinstance(C, (int, float, np.number)):
            raise ValueError("C must be a finite positive real number")
        c_val = float(C)
        if not np.isfinite(c_val) or c_val <= 0.0:
            raise ValueError("C must be finite and strictly positive")
        if not isinstance(fit_intercept, (bool, np.bool_)):
            raise ValueError("fit_intercept must be a boolean")
        if isinstance(threshold, bool) or not isinstance(
            threshold, (int, float, np.number)
        ):
            raise ValueError("threshold must be a finite real number in (0, 1)")
        thr_val = float(threshold)
        if not np.isfinite(thr_val) or not (0.0 < thr_val < 1.0):
            raise ValueError("threshold must lie strictly between 0 and 1")
        if isinstance(max_iterations, bool) or not isinstance(
            max_iterations, (int, np.integer)
        ):
            raise ValueError("max_iterations must be a positive integer")
        if int(max_iterations) <= 0:
            raise ValueError("max_iterations must be positive")
        if isinstance(tolerance, bool) or not isinstance(
            tolerance, (int, float, np.number)
        ):
            raise ValueError("tolerance must be a finite nonnegative real number")
        tol_val = float(tolerance)
        if not np.isfinite(tol_val) or tol_val < 0.0:
            raise ValueError("tolerance must be finite and nonnegative")

    @staticmethod
    def _validate_features(features: ArrayLike) -> NDArray[np.float64]:
        """Validate and coerce ``features`` into a finite 2D float64 array."""
        array = np.asarray(features, dtype=float)
        if array.ndim != 2 or array.shape[0] == 0 or array.shape[1] == 0:
            raise ValueError("features must be a nonempty two-dimensional array")
        if not np.isfinite(array).all():
            raise ValueError("features must contain only finite values")
        return array

    def _objective(
        self,
        design: NDArray[np.float64],
        y_bin: NDArray[np.float64],
        theta: NDArray[np.float64],
        penalty_diag: NDArray[np.float64],
    ) -> float:
        """Compute regularized Bernoulli negative log-likelihood ``J(theta)``."""
        logits = design @ theta
        data_loss = float(np.sum(np.logaddexp(0.0, logits) - y_bin * logits))
        reg_loss = 0.5 * float(np.sum(penalty_diag * (theta**2)))
        return data_loss + reg_loss

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        """Fit binary logistic log-odds parameters using damped Newton / IRLS.

        Parameters
        ----------
        features
            Two-dimensional training matrix of shape ``(n_samples, n_features)``.
        targets
            One-dimensional binary label array of shape ``(n_samples,)``.

        Returns
        -------
        LogisticClassifier
            The fitted classifier instance.

        Raises
        ------
        ValueError
            If hyperparameters are invalid, inputs fail shape/finiteness
            checks, or ``targets`` does not contain exactly two unique classes.
        """
        self._validate_hyperparameters(
            C=self.C,
            fit_intercept=self.fit_intercept,
            threshold=self.threshold,
            max_iterations=self.max_iterations,
            tolerance=self.tolerance,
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
                "LogisticClassifier requires a binary target with exactly 2 classes"
            )
        y_bin = (target_array == classes[1]).astype(float)

        sample_count, feature_count = array.shape
        if self.fit_intercept:
            design = np.column_stack([array, np.ones(sample_count, dtype=float)])
            penalty_diag = np.concatenate(
                [np.full(feature_count, 1.0 / float(self.C)), np.array([0.0])]
            )
        else:
            design = array
            penalty_diag = np.full(feature_count, 1.0 / float(self.C))

        theta = np.zeros(design.shape[1], dtype=float)
        losses: list[float] = []
        converged = False
        n_iter = 0

        for step in range(self.max_iterations):
            logits = design @ theta
            probs = _stable_sigmoid(logits)
            loss = float(
                np.sum(np.logaddexp(0.0, logits) - y_bin * logits)
                + 0.5 * np.sum(penalty_diag * (theta**2))
            )
            losses.append(loss)

            grad = design.T @ (probs - y_bin) + penalty_diag * theta
            if float(np.max(np.abs(grad))) <= self.tolerance:
                converged = True
                break

            weights = np.maximum(probs * (1.0 - probs), 1e-12)
            hessian = (design * weights[:, None]).T @ design + np.diag(penalty_diag)
            try:
                direction = np.linalg.solve(hessian, -grad)
            except np.linalg.LinAlgError:
                jitter = 1e-9 * np.eye(hessian.shape[0], dtype=float)
                direction = np.linalg.solve(hessian + jitter, -grad)

            directional_deriv = float(grad @ direction)
            if directional_deriv >= 0.0:
                direction = -grad
                directional_deriv = -float(grad @ grad)

            step_size = 1.0
            for _ in range(30):
                candidate = theta + step_size * direction
                candidate_loss = self._objective(design, y_bin, candidate, penalty_diag)
                if candidate_loss <= loss + 1e-4 * step_size * directional_deriv:
                    break
                step_size *= 0.5

            theta = theta + step_size * direction
            n_iter = step + 1

        if not converged:
            final_logits = design @ theta
            final_probs = _stable_sigmoid(final_logits)
            final_grad = design.T @ (final_probs - y_bin) + penalty_diag * theta
            if float(np.max(np.abs(final_grad))) <= self.tolerance:
                converged = True
            losses.append(self._objective(design, y_bin, theta, penalty_diag))

        if self.fit_intercept:
            weights_vec = theta[:feature_count]
            bias = float(theta[feature_count])
        else:
            weights_vec = theta
            bias = 0.0

        self.classes_ = classes
        self.coef_ = np.asarray(weights_vec, dtype=float).reshape(1, feature_count)
        self.intercept_ = np.asarray([bias], dtype=float)
        self.n_features_in_ = feature_count
        self.n_samples_fit_ = sample_count
        self.n_iter_ = n_iter
        self.converged_ = converged
        self.loss_history_ = np.asarray(losses, dtype=float)
        return self

    def decision_function(self, features: ArrayLike) -> NDArray[np.float64]:
        """Compute log-odds scores ``X @ coef_[0] + intercept_[0]``.

        Parameters
        ----------
        features
            Two-dimensional matrix with ``n_features_in_`` columns.

        Returns
        -------
        numpy.ndarray of shape (n_samples,)
            Signed log-odds scores for ``classes_[1]``.

        Raises
        ------
        RuntimeError
            If called before :meth:`fit`.
        ValueError
            If ``features`` is empty, not 2D, non-finite, or mismatches
            ``n_features_in_``.
        """
        if not hasattr(self, "coef_"):
            raise RuntimeError("fit must be called before predict")
        array = self._validate_features(features)
        if array.shape[1] != self.n_features_in_:
            raise ValueError("features have the wrong shape for this fitted model")
        return np.asarray(array @ self.coef_[0] + self.intercept_[0], dtype=float)

    def predict_proba(self, features: ArrayLike) -> NDArray[np.float64]:
        """Return calibrated class probabilities ``[P(classes_[0]), P(classes_[1])]``.

        Parameters
        ----------
        features
            Two-dimensional matrix with ``n_features_in_`` columns.

        Returns
        -------
        numpy.ndarray of shape (n_samples, 2)
            Row-stochastic probability estimates in ``classes_`` order.
        """
        logits = self.decision_function(features)
        pos_prob = _stable_sigmoid(logits)
        return np.column_stack([1.0 - pos_prob, pos_prob])

    def predict(self, features: ArrayLike) -> NDArray[np.generic]:
        """Predict binary class labels using ``threshold`` on positive probability.

        Parameters
        ----------
        features
            Two-dimensional matrix with ``n_features_in_`` columns.

        Returns
        -------
        numpy.ndarray of shape (n_samples,)
            Predicted labels from ``classes_``.
        """
        pos_prob = self.predict_proba(features)[:, 1]
        return np.asarray(self.classes_[(pos_prob >= self.threshold).astype(int)])
