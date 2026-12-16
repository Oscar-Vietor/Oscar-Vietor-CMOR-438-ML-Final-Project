"""Principal Component Analysis (PCA) dimensionality-reduction estimator.

This module provides :class:`PCA`, a student-authored orthogonal linear
projection estimator in pure Python and NumPy (with zero ``scikit-learn`` or
external ML library imports) aligned with ``docs/PRODUCT_CONTRACT.md`` for
unsupervised representation learning on strictly non-total, non-leaking feature
matrices (such as the 6 pre-outcome entrant share features of
``bibb_dazubi_modeling_table.csv`` or standardized labor/apprenticeship ratios).
"""

from __future__ import annotations

from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray

from dsm_project.algorithms.student._base import _StudentTransformerMixin


class PCA(_StudentTransformerMixin):
    """Orthogonal linear dimensionality reduction via centered SVD.

    Given a finite feature matrix :math:`X \\in \\mathbb{R}^{n \\times p}` with
    column means :math:`\\bar{x} = \\frac{1}{n} \\sum_{i=1}^{n} x_i` and
    centered matrix :math:`X_c = X - \\mathbf{1}_n \\bar{x}^\\top`, computes the
    thin singular value decomposition:

    .. math::

        X_c = U \\Sigma V^\\top

    where :math:`\\sigma_1 \\ge \\sigma_2 \\ge \\dots \\ge \\sigma_r \\ge 0`
    (:math:`r = \\min(n, p)`). Retaining the top :math:`k = \\text{n\\_components}`
    right singular vectors as rows of :math:`V_k^\\top \\in \\mathbb{R}^{k \\times p}`
    maximizes projected sample variance
    :math:`\\lambda_j = \\sigma_j^2 / \\max(n - 1, 1)` and, by the
    Eckart-Young-Mirsky theorem, minimizes squared Frobenius reconstruction error
    :math:`\\lVert X_c - X_c V_k V_k^\\top \\rVert_F^2 = \\sum_{j > k} \\sigma_j^2`.

    Projection and reconstruction are defined as:

    .. math::

        Z = (X - \\bar{x}^\\top) V_k, \\qquad
        \\widehat{X} = Z V_k^\\top + \\bar{x}^\\top.

    A deterministic sign convention is applied per singular vector using the
    largest-magnitude entry of each left singular vector (falling back to the
    right singular vector when zero) so repeated runs produce identical signs.

    Parameters
    ----------
    n_components
        Number of principal axes to retain (``1 <= n_components <= min(n, p)``),
        or ``None`` to retain all ``min(n_samples, n_features)`` components.
    random_state
        Optional nonnegative integer seed validated for API consistency and
        provenance tracking (full thin SVD with deterministic sign flipping is
        already deterministic).

    Attributes
    ----------
    components_ : numpy.ndarray of shape (n_components_, n_features_in_)
        Orthonormal principal axes in feature space (rows of :math:`V_k^\\top`).
    explained_variance_ : numpy.ndarray of shape (n_components_,)
        Sample variance :math:`\\sigma_j^2 / \\max(n - 1, 1)` along each
        retained principal axis.
    explained_variance_ratio_ : numpy.ndarray of shape (n_components_,)
        Fraction of total sample variance explained by each retained component
        (zeros if total variance is ``0.0``).
    singular_values_ : numpy.ndarray of shape (n_components_,)
        Leading :math:`k` singular values :math:`\\sigma_j` of :math:`X_c`.
    mean_ : numpy.ndarray of shape (n_features_in_,)
        Per-feature empirical mean learned on the training data.
    n_components_ : int
        Number of retained components.
    n_features_in_ : int
        Number of input features validated during :meth:`fit`.
    n_samples_fit_ : int
        Number of training rows observed during :meth:`fit`.

    Notes
    -----
    Assumptions and product fit:

    - Principal axes depend on feature scale; wrap ``PCA`` with a training-only
      ``StandardScaler`` (or fit on comparable-unit features such as the 6
      pre-outcome BIBB DAZUBI entrant shares) so high-variance columns do not
      dominate the leading axes.
    - Fit strictly on non-total, non-leaking feature matrices excluding
      identifiers, suppressed/total rows, and post-outcome targets (e.g.,
      ``early_termination_rate_lq_pct``), and respect grouped/temporal split
      boundaries before any downstream evaluation.
    - Principal axes are identifiable only up to sign (``+v`` vs ``-v``) and
      rotations within repeated-eigenvalue subspaces.
    """

    def __init__(
        self,
        n_components: int | None = None,
        *,
        random_state: int | None = None,
    ) -> None:
        self._validate_hyperparameters(
            n_components=n_components,
            random_state=random_state,
        )
        self.n_components = None if n_components is None else int(n_components)
        self.random_state = None if random_state is None else int(random_state)

    @staticmethod
    def _validate_hyperparameters(
        *,
        n_components: object,
        random_state: object,
    ) -> None:
        """Validate constructor and ``set_params`` hyperparameter values."""
        if n_components is not None and (
            isinstance(n_components, bool)
            or not isinstance(n_components, (int, np.integer))
            or int(n_components) < 1
        ):
            raise ValueError("n_components must be None or an integer >= 1")
        if random_state is not None and (
            isinstance(random_state, bool)
            or not isinstance(random_state, (int, np.integer))
            or int(random_state) < 0
        ):
            raise ValueError("random_state must be None or a nonnegative integer")

    @staticmethod
    def _deterministic_svd_flip(
        u: NDArray[np.float64],
        vt: NDArray[np.float64],
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Enforce deterministic signs on singular vectors."""
        u_flipped = u.copy()
        vt_flipped = vt.copy()
        for idx in range(vt_flipped.shape[0]):
            col = u_flipped[:, idx]
            max_u_idx = int(np.argmax(np.abs(col)))
            if abs(col[max_u_idx]) > 0.0:
                sign = 1.0 if col[max_u_idx] >= 0.0 else -1.0
            else:
                row = vt_flipped[idx]
                max_v_idx = int(np.argmax(np.abs(row)))
                sign = 1.0 if row[max_v_idx] >= 0.0 else -1.0
            u_flipped[:, idx] *= sign
            vt_flipped[idx, :] *= sign
        return u_flipped, vt_flipped

    def fit(
        self,
        features: ArrayLike,
        targets: ArrayLike | None = None,
    ) -> Self:
        """Fit principal axes on centered ``features`` via thin SVD.

        Parameters
        ----------
        features
            Finite two-dimensional training feature matrix of shape
            ``(n_samples, n_features)``.
        targets
            Ignored optional argument retained for ``Pipeline`` compatibility.

        Returns
        -------
        self
            Fitted :class:`PCA` instance.

        Raises
        ------
        ValueError
            If hyperparameters are invalid, ``features`` is empty/non-2D/non-finite,
            or ``n_components > min(n_samples, n_features)``.
        """
        del targets
        self._validate_hyperparameters(
            n_components=self.n_components,
            random_state=self.random_state,
        )
        x = self._validate_features(features)
        n_samples, n_features = x.shape
        max_components = min(n_samples, n_features)

        n_comp = max_components if self.n_components is None else int(self.n_components)
        if n_comp > max_components:
            raise ValueError(
                f"n_components={n_comp} must be <= min(n_samples, n_features)="
                f"{max_components}"
            )

        mean = np.mean(x, axis=0)
        x_centered = x - mean
        u, singular_values, vt = np.linalg.svd(x_centered, full_matrices=False)
        _, vt = self._deterministic_svd_flip(u, vt)

        denom = float(max(n_samples - 1, 1))
        explained_variance_full = (singular_values**2) / denom
        total_variance = float(np.sum(explained_variance_full))
        if total_variance > 0.0:
            explained_variance_ratio_full = explained_variance_full / total_variance
        else:
            explained_variance_ratio_full = np.zeros_like(explained_variance_full)

        self.mean_ = mean
        self.components_ = vt[:n_comp].copy()
        self.explained_variance_ = explained_variance_full[:n_comp].copy()
        self.explained_variance_ratio_ = explained_variance_ratio_full[:n_comp].copy()
        self.singular_values_ = singular_values[:n_comp].copy()
        self.n_components_ = int(n_comp)
        self.n_features_in_ = int(n_features)
        self.n_samples_fit_ = int(n_samples)
        return self

    def _require_fitted(self, features: ArrayLike) -> NDArray[np.float64]:
        """Validate fitted state and feature dimensionality for projection."""
        if not hasattr(self, "components_"):
            raise RuntimeError(
                "fit must be called before transform, inverse_transform, or score"
            )
        x = self._validate_features(features)
        if x.shape[1] != self.n_features_in_:
            raise ValueError(
                f"Expected {self.n_features_in_} features, received {x.shape[1]}"
            )
        return x

    def transform(self, features: ArrayLike) -> NDArray[np.float64]:
        """Project ``features`` onto the retained principal components."""
        x = self._require_fitted(features)
        return (x - self.mean_) @ self.components_.T

    def fit_transform(
        self,
        features: ArrayLike,
        targets: ArrayLike | None = None,
    ) -> NDArray[np.float64]:
        """Fit ``PCA`` on ``features`` and return component scores."""
        self.fit(features, targets)
        return self.transform(features)

    def inverse_transform(self, components: ArrayLike) -> NDArray[np.float64]:
        """Reconstruct feature-space approximations from component scores."""
        if not hasattr(self, "components_"):
            raise RuntimeError(
                "fit must be called before transform, inverse_transform, or score"
            )
        z = self._validate_features(components)
        if z.shape[1] != self.n_components_:
            raise ValueError(
                f"Expected {self.n_components_} components, received {z.shape[1]}"
            )
        return z @ self.components_ + self.mean_

    def score(
        self,
        features: ArrayLike,
        targets: ArrayLike | None = None,
    ) -> float:
        """Return negative mean squared reconstruction error on ``features``."""
        del targets
        x = self._require_fitted(features)
        reconstructed = self.inverse_transform(self.transform(x))
        return -float(np.mean((x - reconstructed) ** 2))
