"""Pure-NumPy Multilayer Perceptron (MLP) estimators for classification and regression.

This module provides :class:`MLPClassifier` and :class:`MLPRegressor` with
vectorized forward/backward propagation, He/Xavier initialization, L2 weight
decay, and mini-batch gradient descent, aligned with CMOR 438 Chapter 13c
(*From neurons to neural networks*) with zero ``scikit-learn`` imports.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal, Self

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from dsm_project.algorithms.student._base import (
    _StudentClassifierMixin,
    _StudentEstimatorBase,
    _StudentRegressorMixin,
)


def _activate(
    z: NDArray[np.float64],
    activation: Literal["relu", "tanh", "logistic"],
) -> NDArray[np.float64]:
    """Apply hidden-layer elementwise nonlinearity ``phi(z)``."""
    if activation == "relu":
        return np.maximum(0.0, z)
    if activation == "tanh":
        return np.tanh(z)
    clipped = np.clip(z, -500.0, 500.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def _activate_grad(
    z: NDArray[np.float64],
    a: NDArray[np.float64],
    activation: Literal["relu", "tanh", "logistic"],
) -> NDArray[np.float64]:
    """Compute derivative ``phi'(z)`` given preactivation ``z`` and post ``a``."""
    if activation == "relu":
        return (z > 0.0).astype(float)
    if activation == "tanh":
        return 1.0 - a * a
    return a * (1.0 - a)


def _softmax(logits: NDArray[np.float64]) -> NDArray[np.float64]:
    """Compute row-wise numerically stable softmax probabilities."""
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp_z = np.exp(np.clip(shifted, -500.0, 500.0))
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)


def _sigmoid(logits: NDArray[np.float64]) -> NDArray[np.float64]:
    """Compute elementwise numerically stable logistic sigmoid."""
    return 1.0 / (1.0 + np.exp(-np.clip(logits, -500.0, 500.0)))


class _MLPBase(_StudentEstimatorBase):
    """Shared architecture validation, initialization, and backpropagation."""

    def __init__(
        self,
        hidden_layer_sizes: Sequence[int] = (32,),
        activation: Literal["relu", "tanh", "logistic"] = "relu",
        alpha: float = 1e-4,
        learning_rate_init: float = 0.01,
        max_iter: int = 300,
        batch_size: int = 32,
        tol: float = 1e-4,
        random_state: int | None = None,
    ) -> None:
        parsed_layers = self._validate_hyperparameters(
            hidden_layer_sizes=hidden_layer_sizes,
            activation=activation,
            alpha=alpha,
            learning_rate_init=learning_rate_init,
            max_iter=max_iter,
            batch_size=batch_size,
            tol=tol,
            random_state=random_state,
        )
        self.hidden_layer_sizes = (
            hidden_layer_sizes
            if isinstance(hidden_layer_sizes, tuple)
            and all(type(w) is int for w in hidden_layer_sizes)
            else tuple(parsed_layers)
        )
        self.activation = activation
        self.alpha = float(alpha)
        self.learning_rate_init = float(learning_rate_init)
        self.max_iter = int(max_iter)
        self.batch_size = int(batch_size)
        self.tol = float(tol)
        self.random_state = None if random_state is None else int(random_state)

    @staticmethod
    def _validate_hyperparameters(
        *,
        hidden_layer_sizes: object,
        activation: object,
        alpha: object,
        learning_rate_init: object,
        max_iter: object,
        batch_size: object,
        tol: object,
        random_state: object,
    ) -> list[int]:
        """Validate constructor and fit-time MLP hyperparameters."""
        if (
            isinstance(hidden_layer_sizes, (str, bytes))
            or not isinstance(hidden_layer_sizes, Sequence)
            or len(hidden_layer_sizes) == 0
        ):
            raise ValueError("hidden_layer_sizes must be a non-empty sequence of ints")
        parsed_layers: list[int] = []
        for width in hidden_layer_sizes:
            if (
                isinstance(width, bool)
                or not isinstance(width, (int, np.integer))
                or int(width) < 1
            ):
                raise ValueError("hidden_layer_sizes entries must be positive integers")
            parsed_layers.append(int(width))

        if activation not in ("relu", "tanh", "logistic"):
            raise ValueError("activation must be 'relu', 'tanh', or 'logistic'")
        if (
            isinstance(alpha, bool)
            or not isinstance(alpha, (int, float, np.number))
            or not np.isfinite(float(alpha))
            or float(alpha) < 0.0
        ):
            raise ValueError("alpha must be finite and >= 0.0")
        if (
            isinstance(learning_rate_init, bool)
            or not isinstance(learning_rate_init, (int, float, np.number))
            or not np.isfinite(float(learning_rate_init))
            or float(learning_rate_init) <= 0.0
        ):
            raise ValueError("learning_rate_init must be finite and > 0.0")
        if (
            isinstance(max_iter, bool)
            or not isinstance(max_iter, (int, np.integer))
            or int(max_iter) < 1
        ):
            raise ValueError("max_iter must be a positive integer")
        if (
            isinstance(batch_size, bool)
            or not isinstance(batch_size, (int, np.integer))
            or int(batch_size) < 1
        ):
            raise ValueError("batch_size must be a positive integer")
        if (
            isinstance(tol, bool)
            or not isinstance(tol, (int, float, np.number))
            or not np.isfinite(float(tol))
            or float(tol) < 0.0
        ):
            raise ValueError("tol must be finite and >= 0.0")
        if random_state is not None and (
            isinstance(random_state, bool)
            or not isinstance(random_state, (int, np.integer))
        ):
            raise ValueError("random_state must be None or an integer")
        return parsed_layers

    def _init_weights(
        self,
        layer_sizes: tuple[int, ...],
        rng: np.random.Generator,
    ) -> tuple[list[NDArray[np.float64]], list[NDArray[np.float64]]]:
        """Initialize weights using He (ReLU) or Xavier/Glorot scaling."""
        coefs: list[NDArray[np.float64]] = []
        intercepts: list[NDArray[np.float64]] = []
        n_layers = len(layer_sizes) - 1
        for idx in range(n_layers):
            fan_in, fan_out = layer_sizes[idx], layer_sizes[idx + 1]
            is_hidden = idx < n_layers - 1
            if is_hidden and self.activation == "relu":
                scale = np.sqrt(2.0 / fan_in)
            else:
                scale = np.sqrt(2.0 / (fan_in + fan_out))
            coefs.append(rng.normal(0.0, scale, size=(fan_in, fan_out)))
            intercepts.append(np.zeros(fan_out, dtype=float))
        return coefs, intercepts

    def _forward(
        self,
        features: NDArray[np.float64],
        coefs: list[NDArray[np.float64]],
        intercepts: list[NDArray[np.float64]],
    ) -> tuple[list[NDArray[np.float64]], list[NDArray[np.float64]]]:
        """Run forward pass storing preactivations ``z`` and postactivations ``a``."""
        activations: list[NDArray[np.float64]] = [features]
        preactivations: list[NDArray[np.float64]] = []
        n_layers = len(coefs)
        a_curr = features
        for idx in range(n_layers):
            z_curr = a_curr @ coefs[idx] + intercepts[idx]
            preactivations.append(z_curr)
            if idx < n_layers - 1:
                a_curr = _activate(z_curr, self.activation)
            else:
                a_curr = z_curr
            activations.append(a_curr)
        return activations, preactivations

    def _backprop_from_output_delta(
        self,
        delta_out: NDArray[np.float64],
        activations: list[NDArray[np.float64]],
        preactivations: list[NDArray[np.float64]],
        coefs: list[NDArray[np.float64]],
        n_samples: int,
        n_total: int | None = None,
    ) -> tuple[list[NDArray[np.float64]], list[NDArray[np.float64]]]:
        """Backpropagate ``delta_out = dL/dz_out`` to all weights and biases."""
        n_layers = len(coefs)
        reg_denom = n_samples if n_total is None else n_total
        grad_w: list[NDArray[np.float64]] = [np.empty(0)] * n_layers
        grad_b: list[NDArray[np.float64]] = [np.empty(0)] * n_layers

        delta = delta_out
        for idx in range(n_layers - 1, -1, -1):
            grad_w[idx] = (activations[idx].T @ delta) / n_samples + (
                self.alpha / reg_denom
            ) * coefs[idx]
            grad_b[idx] = np.sum(delta, axis=0) / n_samples
            if idx > 0:
                d_act = _activate_grad(
                    preactivations[idx - 1], activations[idx], self.activation
                )
                delta = (delta @ coefs[idx].T) * d_act
        return grad_w, grad_b


class MLPClassifier(_StudentClassifierMixin, _MLPBase):
    """Feedforward Multilayer Perceptron classifier using pure NumPy.

    Trains a dense network :math:`z^\\ell = a^{\\ell-1} W^\\ell + b^\\ell`,
    :math:`a^\\ell = \\phi(z^\\ell)` minimizing binary sigmoid or multiclass
    softmax cross-entropy loss with L2 regularization :math:`\\frac{\\alpha}{2n}
    \\sum_\\ell \\lVert W^\\ell \\rVert_F^2` via mini-batch gradient descent with
    heavy-ball momentum (``0.9``) (CMOR 438 Chapter 13c).

    Parameters
    ----------
    hidden_layer_sizes
        Tuple of positive integers giving the width of each hidden layer.
    activation
        Hidden-layer activation function: ``"relu"``, ``"tanh"``, or
        ``"logistic"``.
    alpha
        Nonnegative L2 regularization strength.
    learning_rate_init
        Positive constant step size for mini-batch gradient updates.
    max_iter
        Maximum number of training epochs (``>= 1``).
    batch_size
        Mini-batch size (``>= 1``).
    tol
        Nonnegative convergence tolerance on epoch-to-epoch loss improvement.
    random_state
        Optional integer seed controlling weight initialization and batch
        shuffling.

    Attributes
    ----------
    coefs_ : list[numpy.ndarray]
        Learned weight matrices :math:`W^\\ell` for each layer.
    intercepts_ : list[numpy.ndarray]
        Learned bias vectors :math:`b^\\ell` for each layer.
    loss_curve_ : list[float]
        Full-dataset regularized cross-entropy loss at the end of each epoch.
    n_iter_ : int
        Number of training epochs executed.
    classes_ : numpy.ndarray of shape (n_classes_,)
        Sorted unique class labels observed during :meth:`fit`.
    n_classes_ : int
        Number of distinct classes observed during :meth:`fit`.
    n_features_in_ : int
        Number of input features validated during :meth:`fit`.
    """

    def __init__(
        self,
        hidden_layer_sizes: Sequence[int] = (32,),
        activation: Literal["relu", "tanh", "logistic"] = "relu",
        alpha: float = 1e-4,
        learning_rate_init: float = 0.01,
        max_iter: int = 300,
        batch_size: int = 32,
        tol: float = 1e-4,
        random_state: int | None = None,
    ) -> None:
        super().__init__(
            hidden_layer_sizes=hidden_layer_sizes,
            activation=activation,
            alpha=alpha,
            learning_rate_init=learning_rate_init,
            max_iter=max_iter,
            batch_size=batch_size,
            tol=tol,
            random_state=random_state,
        )

    def _loss_and_grads(
        self,
        features: NDArray[np.float64],
        y_encoded: NDArray[np.int64],
        n_classes: int,
        coefs: list[NDArray[np.float64]],
        intercepts: list[NDArray[np.float64]],
        n_total: int | None = None,
    ) -> tuple[float, list[NDArray[np.float64]], list[NDArray[np.float64]]]:
        """Compute regularized cross-entropy loss and exact gradients."""
        n_samples = features.shape[0]
        reg_denom = n_samples if n_total is None else n_total
        activations, preactivations = self._forward(features, coefs, intercepts)
        logits = activations[-1]

        if n_classes == 2:
            z = logits[:, 0]
            probs = _sigmoid(z)
            y_bin = y_encoded.astype(float)
            data_loss = float(
                np.mean(np.maximum(z, 0.0) - z * y_bin + np.log1p(np.exp(-np.abs(z))))
            )
            delta_out = (probs - y_bin)[:, None]
        else:
            probs = _softmax(logits)
            one_hot = np.zeros((n_samples, n_classes), dtype=float)
            one_hot[np.arange(n_samples), y_encoded] = 1.0
            shifted = logits - np.max(logits, axis=1, keepdims=True)
            log_probs = shifted - np.log(np.sum(np.exp(shifted), axis=1, keepdims=True))
            data_loss = -float(np.mean(log_probs[np.arange(n_samples), y_encoded]))
            delta_out = probs - one_hot

        l2_loss = (
            0.5 * self.alpha * sum(float(np.sum(w * w)) for w in coefs) / reg_denom
        )
        grad_w, grad_b = self._backprop_from_output_delta(
            delta_out, activations, preactivations, coefs, n_samples, n_total=reg_denom
        )
        return data_loss + l2_loss, grad_w, grad_b

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        """Fit the MLP classifier using mini-batch gradient descent (momentum 0.9)."""
        self._validate_hyperparameters(
            hidden_layer_sizes=self.hidden_layer_sizes,
            activation=self.activation,
            alpha=self.alpha,
            learning_rate_init=self.learning_rate_init,
            max_iter=self.max_iter,
            batch_size=self.batch_size,
            tol=self.tol,
            random_state=self.random_state,
        )
        array = self._validate_features(features)
        y_raw = np.asarray(targets)
        if y_raw.ndim != 1 or y_raw.shape[0] != array.shape[0]:
            raise ValueError("targets must contain one label per observation")
        if pd.isna(y_raw).any():
            raise ValueError("targets must not contain missing values")
        if np.issubdtype(y_raw.dtype, np.floating) and not np.isfinite(y_raw).all():
            raise ValueError("targets must not contain missing or non-finite values")

        classes, y_encoded = np.unique(y_raw, return_inverse=True)
        n_classes = int(classes.shape[0])
        if n_classes < 2:
            raise ValueError("MLPClassifier requires at least two distinct classes")

        n_samples, n_features = array.shape
        out_dim = 1 if n_classes == 2 else n_classes
        layer_sizes = (n_features, *self.hidden_layer_sizes, out_dim)
        rng = np.random.default_rng(self.random_state)
        coefs, intercepts = self._init_weights(layer_sizes, rng)

        y_int = np.asarray(y_encoded, dtype=np.int64)
        eff_batch = min(self.batch_size, n_samples)
        vel_w = [np.zeros_like(w) for w in coefs]
        vel_b = [np.zeros_like(b) for b in intercepts]
        loss_curve: list[float] = []
        no_improve = 0
        best_loss = np.inf

        for epoch in range(1, self.max_iter + 1):
            perm = rng.permutation(n_samples)
            for start in range(0, n_samples, eff_batch):
                idx = perm[start : start + eff_batch]
                _, grad_w, grad_b = self._loss_and_grads(
                    array[idx],
                    y_int[idx],
                    n_classes,
                    coefs,
                    intercepts,
                    n_total=n_samples,
                )
                for layer_idx in range(len(coefs)):
                    vel_w[layer_idx] = 0.9 * vel_w[layer_idx] - (
                        self.learning_rate_init * grad_w[layer_idx]
                    )
                    vel_b[layer_idx] = 0.9 * vel_b[layer_idx] - (
                        self.learning_rate_init * grad_b[layer_idx]
                    )
                    coefs[layer_idx] += vel_w[layer_idx]
                    intercepts[layer_idx] += vel_b[layer_idx]

            epoch_loss, _, _ = self._loss_and_grads(
                array, y_int, n_classes, coefs, intercepts
            )
            loss_curve.append(epoch_loss)
            if epoch_loss < best_loss - self.tol:
                best_loss = epoch_loss
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= 10:
                    n_iter = epoch
                    break
        else:
            n_iter = self.max_iter

        self.coefs_ = coefs
        self.intercepts_ = intercepts
        self.loss_curve_ = loss_curve
        self.n_iter_ = int(n_iter)
        self.classes_ = classes
        self.n_classes_ = n_classes
        self.n_features_in_ = int(n_features)
        return self

    def predict_proba(self, features: ArrayLike) -> NDArray[np.float64]:
        """Predict class probabilities for each row in ``features``."""
        if not hasattr(self, "coefs_"):
            raise RuntimeError("fit must be called before predict")
        array = self._validate_features(features)
        if array.shape[1] != self.n_features_in_:
            raise ValueError("features have the wrong shape for this fitted model")
        activations, _ = self._forward(array, self.coefs_, self.intercepts_)
        logits = activations[-1]
        if self.n_classes_ == 2:
            pos = _sigmoid(logits[:, 0])
            return np.column_stack([1.0 - pos, pos])
        return _softmax(logits)

    def predict(self, features: ArrayLike) -> NDArray[np.generic]:
        """Predict class labels using maximum predicted probability."""
        proba = self.predict_proba(features)
        return np.asarray(self.classes_[np.argmax(proba, axis=1)])


class MLPRegressor(_StudentRegressorMixin, _MLPBase):
    """Feedforward Multilayer Perceptron regressor using pure NumPy.

    Trains a dense network with linear output layer minimizing regularized half
    mean squared error
    :math:`\\frac{1}{2n}\\sum_{i=1}^{n}(\\hat{y}_i - y_i)^2 + \\frac{\\alpha}{2n}
    \\sum_\\ell \\lVert W^\\ell \\rVert_F^2` via mini-batch gradient descent with
    heavy-ball momentum (``0.9``) (CMOR 438 Chapter 13c).

    Parameters
    ----------
    hidden_layer_sizes
        Tuple of positive integers giving the width of each hidden layer.
    activation
        Hidden-layer activation function: ``"relu"``, ``"tanh"``, or
        ``"logistic"``.
    alpha
        Nonnegative L2 regularization strength.
    learning_rate_init
        Positive constant step size for mini-batch gradient updates.
    max_iter
        Maximum number of training epochs (``>= 1``).
    batch_size
        Mini-batch size (``>= 1``).
    tol
        Nonnegative convergence tolerance on epoch-to-epoch loss improvement.
    random_state
        Optional integer seed controlling weight initialization and batch
        shuffling.

    Attributes
    ----------
    coefs_ : list[numpy.ndarray]
        Learned weight matrices :math:`W^\\ell` for each layer.
    intercepts_ : list[numpy.ndarray]
        Learned bias vectors :math:`b^\\ell` for each layer.
    loss_curve_ : list[float]
        Full-dataset regularized half-MSE loss at the end of each epoch.
    n_iter_ : int
        Number of training epochs executed.
    n_features_in_ : int
        Number of input features validated during :meth:`fit`.
    """

    def __init__(
        self,
        hidden_layer_sizes: Sequence[int] = (32,),
        activation: Literal["relu", "tanh", "logistic"] = "relu",
        alpha: float = 1e-4,
        learning_rate_init: float = 0.01,
        max_iter: int = 300,
        batch_size: int = 32,
        tol: float = 1e-4,
        random_state: int | None = None,
    ) -> None:
        super().__init__(
            hidden_layer_sizes=hidden_layer_sizes,
            activation=activation,
            alpha=alpha,
            learning_rate_init=learning_rate_init,
            max_iter=max_iter,
            batch_size=batch_size,
            tol=tol,
            random_state=random_state,
        )

    def _loss_and_grads(
        self,
        features: NDArray[np.float64],
        targets: NDArray[np.float64],
        coefs: list[NDArray[np.float64]],
        intercepts: list[NDArray[np.float64]],
        n_total: int | None = None,
    ) -> tuple[float, list[NDArray[np.float64]], list[NDArray[np.float64]]]:
        """Compute regularized half-MSE loss and exact gradients."""
        n_samples = features.shape[0]
        reg_denom = n_samples if n_total is None else n_total
        activations, preactivations = self._forward(features, coefs, intercepts)
        preds = activations[-1][:, 0]
        diff = preds - targets
        data_loss = 0.5 * float(np.mean(diff * diff))
        l2_loss = (
            0.5 * self.alpha * sum(float(np.sum(w * w)) for w in coefs) / reg_denom
        )
        grad_w, grad_b = self._backprop_from_output_delta(
            diff[:, None],
            activations,
            preactivations,
            coefs,
            n_samples,
            n_total=reg_denom,
        )
        return data_loss + l2_loss, grad_w, grad_b

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        """Fit the MLP regressor using mini-batch gradient descent (momentum 0.9)."""
        self._validate_hyperparameters(
            hidden_layer_sizes=self.hidden_layer_sizes,
            activation=self.activation,
            alpha=self.alpha,
            learning_rate_init=self.learning_rate_init,
            max_iter=self.max_iter,
            batch_size=self.batch_size,
            tol=self.tol,
            random_state=self.random_state,
        )
        array = self._validate_features(features)
        y = np.asarray(targets, dtype=float)
        if y.ndim != 1 or y.shape[0] != array.shape[0]:
            raise ValueError("targets must contain one value per observation")
        if not np.isfinite(y).all():
            raise ValueError("targets must contain only finite values")

        n_samples, n_features = array.shape
        layer_sizes = (n_features, *self.hidden_layer_sizes, 1)
        rng = np.random.default_rng(self.random_state)
        coefs, intercepts = self._init_weights(layer_sizes, rng)

        eff_batch = min(self.batch_size, n_samples)
        vel_w = [np.zeros_like(w) for w in coefs]
        vel_b = [np.zeros_like(b) for b in intercepts]
        loss_curve: list[float] = []
        no_improve = 0
        best_loss = np.inf

        for epoch in range(1, self.max_iter + 1):
            perm = rng.permutation(n_samples)
            for start in range(0, n_samples, eff_batch):
                idx = perm[start : start + eff_batch]
                _, grad_w, grad_b = self._loss_and_grads(
                    array[idx], y[idx], coefs, intercepts, n_total=n_samples
                )
                for layer_idx in range(len(coefs)):
                    vel_w[layer_idx] = 0.9 * vel_w[layer_idx] - (
                        self.learning_rate_init * grad_w[layer_idx]
                    )
                    vel_b[layer_idx] = 0.9 * vel_b[layer_idx] - (
                        self.learning_rate_init * grad_b[layer_idx]
                    )
                    coefs[layer_idx] += vel_w[layer_idx]
                    intercepts[layer_idx] += vel_b[layer_idx]

            epoch_loss, _, _ = self._loss_and_grads(array, y, coefs, intercepts)
            loss_curve.append(epoch_loss)
            if epoch_loss < best_loss - self.tol:
                best_loss = epoch_loss
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= 10:
                    n_iter = epoch
                    break
        else:
            n_iter = self.max_iter

        self.coefs_ = coefs
        self.intercepts_ = intercepts
        self.loss_curve_ = loss_curve
        self.n_iter_ = int(n_iter)
        self.n_features_in_ = int(n_features)
        return self

    def predict(self, features: ArrayLike) -> NDArray[np.float64]:
        """Predict continuous targets for each row in ``features``."""
        if not hasattr(self, "coefs_"):
            raise RuntimeError("fit must be called before predict")
        array = self._validate_features(features)
        if array.shape[1] != self.n_features_in_:
            raise ValueError("features have the wrong shape for this fitted model")
        activations, _ = self._forward(array, self.coefs_, self.intercepts_)
        return activations[-1][:, 0].copy()
