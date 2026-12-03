"""Closed-form L2-regularized (Ridge) linear regression estimator.

This module provides :class:`RidgeRegressor`, the project's student-authored
regularized linear model for the regression track in
``docs/PRODUCT_CONTRACT.md`` (including the flagship German BIBB DAZUBI
2025 state-occupation early-termination regression task predicting
``early_termination_rate_lq_pct`` from strictly pre-outcome entrant shares
under ``occupation_name`` grouped splits with zero target leakage).
"""

from __future__ import annotations

from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, RegressorMixin


class RidgeRegressor(RegressorMixin, BaseEstimator):
    """Fit an L2-regularized affine linear model in closed form via SVD.

    Solves the ridge regression objective over feature matrix
    :math:`X \\in \\mathbb{R}^{n \\times p}` and continuous target vector
    :math:`y \\in \\mathbb{R}^n`:

    .. math::

        \\min_{w \\in \\mathbb{R}^p,\\; b \\in \\mathbb{R}}
        \\; \\frac{1}{2} \\lVert X w + b \\mathbf{1}_n - y \\rVert_2^2
        + \\frac{\\alpha}{2} \\lVert w \\rVert_2^2

    where the scalar intercept :math:`b` is unpenalized when
    ``fit_intercept=True`` (computed analytically as
    :math:`\\hat{b} = \\bar{y} - \\bar{x}^\\top \\hat{w}`) and fixed to
    ``0.0`` when ``fit_intercept=False``. Using the thin singular value
    decomposition :math:`\\tilde{X} = U \\Sigma V^\\top` of the centered
    design matrix avoids explicitly squaring the condition number
    :math:`\\kappa(\\tilde{X})` in normal equations
    :math:`(\\tilde{X}^\\top \\tilde{X} + \\alpha I_p) w = \\tilde{X}^\\top \\tilde{y}`
    and remains well-defined when :math:`\\tilde{X}` is near-collinear or
    rank-deficient (such as compositional German schooling shares whose sum
    approaches 100%).

    Parameters
    ----------
    alpha
        Nonnegative finite L2 penalty strength (:math:`\\alpha \\ge 0`).
        Setting ``alpha=0.0`` yields the minimum-norm ordinary least-squares
        solution via the Moore-Penrose pseudoinverse.
    fit_intercept
        Whether to learn an unpenalized intercept by centering features and
        targets with training-split means before solving for ``coef_``.

    Attributes
    ----------
    coef_ : numpy.ndarray of shape (n_features_in_,)
        Estimated feature weight vector :math:`\\hat{w}`.
    intercept_ : float
        Estimated scalar intercept :math:`\\hat{b}` (``0.0`` when
        ``fit_intercept=False``).
    n_features_in_ : int
        Number of input features validated during :meth:`fit`.
    n_samples_fit_ : int
        Number of training rows observed during :meth:`fit`.
    singular_values_ : numpy.ndarray
        Singular values :math:`\\sigma_j` of the centered (or uncentered when
        ``fit_intercept=False``) design matrix.
    effective_degrees_of_freedom_ : float
        Ridge effective degrees of freedom
        :math:`\\sum_j \\sigma_j^2 / (\\sigma_j^2 + \\alpha)`.
    training_objective_ : float
        Value of the half sum-of-squares plus L2 penalty objective evaluated
        at ``(coef_, intercept_)`` on the training inputs.

    Notes
    -----
    Assumptions and product fit:

    - Features and targets are finite real arrays measured on standardized or
      comparable scales before fitting (wrap with ``StandardScaler`` inside a
      ``Pipeline`` when predictors differ in units so the L2 penalty treats
      features symmetrically).
    - Fits the ``Linear regression (Primary baseline)`` row of the
      Task-Algorithm Matrix in ``docs/PRODUCT_CONTRACT.md`` and targets the
      BIBB DAZUBI grouped regression task (``early_termination_rate_lq_pct``
      grouped by ``occupation_name``) without mixing suppressed/total rows
      or post-outcome columns.
    - Failure conditions: raises ``ValueError`` on negative or non-finite
      ``alpha``, empty/wrong-rank/non-finite inputs, or mismatched feature
      counts; raises ``RuntimeError`` if :meth:`predict` is called prior to
      :meth:`fit`.
    """

    def __init__(
        self,
        alpha: float = 1.0,
        *,
        fit_intercept: bool = True,
    ) -> None:
        self._validate_hyperparameters(alpha=alpha, fit_intercept=fit_intercept)
        self.alpha = float(alpha)
        self.fit_intercept = bool(fit_intercept)

    @staticmethod
    def _validate_hyperparameters(*, alpha: float, fit_intercept: object) -> None:
        """Validate ``alpha`` and ``fit_intercept`` invariants."""
        if isinstance(alpha, bool) or not isinstance(alpha, (int, float, np.number)):
            raise ValueError("alpha must be a finite nonnegative real number")
        alpha_val = float(alpha)
        if not np.isfinite(alpha_val) or alpha_val < 0.0:
            raise ValueError("alpha must be finite and nonnegative")
        if not isinstance(fit_intercept, (bool, np.bool_)):
            raise ValueError("fit_intercept must be a boolean")

    @staticmethod
    def _validate_features(features: ArrayLike) -> NDArray[np.float64]:
        """Validate and coerce ``features`` into a finite 2D float64 array."""
        array = np.asarray(features, dtype=float)
        if array.ndim != 2 or array.shape[0] == 0 or array.shape[1] == 0:
            raise ValueError("features must be a nonempty two-dimensional array")
        if not np.isfinite(array).all():
            raise ValueError("features must contain only finite values")
        return array

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        """Fit L2-regularized weights and optional intercept via thin SVD.

        Parameters
        ----------
        features
            Two-dimensional training matrix of shape ``(n_samples, n_features)``.
        targets
            One-dimensional finite target vector of shape ``(n_samples,)``.

        Returns
        -------
        RidgeRegressor
            The fitted estimator instance.

        Raises
        ------
        ValueError
            If hyperparameters, shapes, or finiteness constraints are violated.
        """
        self._validate_hyperparameters(
            alpha=self.alpha, fit_intercept=self.fit_intercept
        )
        array = self._validate_features(features)
        target_array = np.asarray(targets, dtype=float)
        if target_array.shape != (array.shape[0],):
            raise ValueError("targets must contain one value per observation")
        if not np.isfinite(target_array).all():
            raise ValueError("targets must contain only finite values")

        sample_count, feature_count = array.shape
        alpha_val = float(self.alpha)

        if self.fit_intercept:
            x_mean = array.mean(axis=0)
            y_mean = float(target_array.mean())
            x_centered = array - x_mean
            y_centered = target_array - y_mean
        else:
            x_mean = np.zeros(feature_count, dtype=float)
            y_mean = 0.0
            x_centered = array
            y_centered = target_array

        u_mat, singular_values, vt_mat = np.linalg.svd(x_centered, full_matrices=False)
        if alpha_val > 0.0:
            filter_factors = singular_values / (singular_values**2 + alpha_val)
            dof_terms = (singular_values**2) / (singular_values**2 + alpha_val)
        else:
            sigma_max = float(singular_values[0]) if singular_values.size else 0.0
            rank_tol = (
                max(sample_count, feature_count) * np.finfo(float).eps * sigma_max
            )
            nonzero = singular_values > rank_tol
            safe_sv = np.where(nonzero, singular_values, 1.0)
            filter_factors = np.where(nonzero, 1.0 / safe_sv, 0.0)
            dof_terms = nonzero.astype(float)

        projected = u_mat.T @ y_centered
        weights = vt_mat.T @ (filter_factors * projected)
        intercept = float(y_mean - x_mean @ weights) if self.fit_intercept else 0.0

        residual = array @ weights + intercept - target_array
        objective = 0.5 * (
            float(residual @ residual) + alpha_val * float(weights @ weights)
        )

        self.coef_ = np.asarray(weights, dtype=float)
        self.intercept_ = intercept
        self.n_features_in_ = feature_count
        self.n_samples_fit_ = sample_count
        self.singular_values_ = np.asarray(singular_values, dtype=float)
        self.effective_degrees_of_freedom_ = float(dof_terms.sum())
        self.training_objective_ = float(objective)
        return self

    def predict(self, features: ArrayLike) -> NDArray[np.float64]:
        """Predict continuous targets for validated input observations.

        Parameters
        ----------
        features
            Two-dimensional matrix with ``n_features_in_`` columns.

        Returns
        -------
        numpy.ndarray of shape (n_samples,)
            Predicted continuous values ``features @ coef_ + intercept_``.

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
        return np.asarray(array @ self.coef_ + self.intercept_, dtype=float)
