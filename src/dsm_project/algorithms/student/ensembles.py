"""Pure-NumPy ensemble estimators: Random Forests and Gradient Boosting.

This module implements :class:`RandomForestClassifier`,
:class:`RandomForestRegressor`, :class:`GradientBoostingRegressor`, and
:class:`GradientBoostingClassifier` in pure Python/NumPy (zero
``scikit-learn`` imports), aligned with CMOR 438 Chapter 16 (*Ensemble
learning: forests, boosting, and model combination*).
"""

from __future__ import annotations

from typing import Literal, Self

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from dsm_project.algorithms.student._base import (
    _StudentClassifierMixin,
    _StudentRegressorMixin,
)
from dsm_project.algorithms.student.trees import (
    DecisionTreeRegressor,
    _node_impurity,
    _resolve_max_features,
    _TreeNode,
    _vectorized_impurity,
)


class _RFClassificationTree:
    """Lightweight CART classification tree supporting per-split ``max_features``."""

    def __init__(
        self,
        *,
        max_depth: int | None,
        min_samples_split: int,
        min_samples_leaf: int,
        n_subfeatures: int,
        rng: np.random.Generator,
    ) -> None:
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.n_subfeatures = n_subfeatures
        self.rng = rng

    def fit(
        self,
        features: NDArray[np.float64],
        y_encoded: NDArray[np.int64],
        n_classes: int,
    ) -> Self:
        n_samples, n_features = features.shape
        raw_importances = np.zeros(n_features, dtype=float)
        self.n_classes_ = n_classes
        self.tree_ = self._build(
            features,
            y_encoded,
            depth=0,
            total_samples=n_samples,
            n_classes=n_classes,
            raw_importances=raw_importances,
        )
        total_imp = float(raw_importances.sum())
        self.feature_importances_ = (
            raw_importances / total_imp if total_imp > 0.0 else raw_importances
        )
        return self

    def _best_split(
        self,
        features: NDArray[np.float64],
        y_encoded: NDArray[np.int64],
        total_samples: int,
        n_classes: int,
    ) -> tuple[int, float, float] | None:
        n_samples, n_features = features.shape
        counts = np.bincount(y_encoded, minlength=n_classes).astype(float)
        node_imp = _node_impurity(counts, float(n_samples), "gini")
        if node_imp <= 1e-15:
            return None

        if self.n_subfeatures < n_features:
            cand_cols = self.rng.choice(
                n_features, size=self.n_subfeatures, replace=False
            )
        else:
            cand_cols = np.arange(n_features)

        best_gain = -1.0
        best_feature = -1
        best_threshold = 0.0

        for col in cand_cols:
            col_idx = int(col)
            x_col = features[:, col_idx]
            order = np.argsort(x_col, kind="mergesort")
            x_sorted = x_col[order]
            y_sorted = y_encoded[order]

            distinct = x_sorted[1:] > x_sorted[:-1]
            if not np.any(distinct):
                continue

            left_n = np.arange(1, n_samples, dtype=float)
            right_n = n_samples - left_n
            valid = (
                distinct
                & (left_n >= self.min_samples_leaf)
                & (right_n >= self.min_samples_leaf)
            )
            if not np.any(valid):
                continue

            one_hot = np.zeros((n_samples, n_classes), dtype=float)
            one_hot[np.arange(n_samples), y_sorted] = 1.0
            left_counts = np.cumsum(one_hot[:-1], axis=0)
            right_counts = counts[None, :] - left_counts

            left_imp = _vectorized_impurity(left_counts, left_n, "gini")
            right_imp = _vectorized_impurity(right_counts, right_n, "gini")
            weighted_child = (left_n * left_imp + right_n * right_imp) / n_samples
            gains = (n_samples / total_samples) * (node_imp - weighted_child)
            gains = np.where(valid, gains, -np.inf)

            best_pos = int(np.argmax(gains))
            gain = float(gains[best_pos])
            if gain > best_gain + 1e-15:
                best_gain = gain
                best_feature = col_idx
                best_threshold = 0.5 * float(
                    x_sorted[best_pos] + x_sorted[best_pos + 1]
                )

        if best_feature < 0 or best_gain <= 0.0:
            return None
        return best_feature, best_threshold, best_gain

    def _build(
        self,
        features: NDArray[np.float64],
        y_encoded: NDArray[np.int64],
        *,
        depth: int,
        total_samples: int,
        n_classes: int,
        raw_importances: NDArray[np.float64],
    ) -> _TreeNode:
        n_samples = int(features.shape[0])
        counts = np.bincount(y_encoded, minlength=n_classes).astype(float)
        probs = counts / float(n_samples)
        node_imp = _node_impurity(counts, float(n_samples), "gini")

        at_max_depth = self.max_depth is not None and depth >= self.max_depth
        if (
            at_max_depth
            or n_samples < self.min_samples_split
            or n_samples < 2 * self.min_samples_leaf
            or node_imp <= 1e-15
        ):
            return _TreeNode(value=probs, impurity=node_imp, n_samples=n_samples)

        split = self._best_split(features, y_encoded, total_samples, n_classes)
        if split is None:
            return _TreeNode(value=probs, impurity=node_imp, n_samples=n_samples)

        feat_idx, threshold, gain = split
        raw_importances[feat_idx] += gain
        left_mask = features[:, feat_idx] <= threshold
        right_mask = ~left_mask

        return _TreeNode(
            value=probs,
            impurity=node_imp,
            n_samples=n_samples,
            feature_index=feat_idx,
            threshold=threshold,
            left=self._build(
                features[left_mask],
                y_encoded[left_mask],
                depth=depth + 1,
                total_samples=total_samples,
                n_classes=n_classes,
                raw_importances=raw_importances,
            ),
            right=self._build(
                features[right_mask],
                y_encoded[right_mask],
                depth=depth + 1,
                total_samples=total_samples,
                n_classes=n_classes,
                raw_importances=raw_importances,
            ),
        )

    def predict_proba(self, features: NDArray[np.float64]) -> NDArray[np.float64]:
        rows = []
        for row in features:
            node = self.tree_
            while not node.is_leaf:
                assert node.feature_index is not None and node.threshold is not None
                assert node.left is not None and node.right is not None
                node = (
                    node.left
                    if row[node.feature_index] <= node.threshold
                    else node.right
                )
            rows.append(node.value)
        return np.vstack(rows)


def _validate_forest_params(
    n_estimators: int,
    max_depth: int | None,
    min_samples_split: int,
    min_samples_leaf: int,
    random_state: int | None,
) -> None:
    if (
        isinstance(n_estimators, bool)
        or not isinstance(n_estimators, (int, np.integer))
        or int(n_estimators) < 1
    ):
        raise ValueError("n_estimators must be a positive integer")
    if max_depth is not None and (
        isinstance(max_depth, bool)
        or not isinstance(max_depth, (int, np.integer))
        or int(max_depth) < 1
    ):
        raise ValueError("max_depth must be None or a positive integer")
    if (
        isinstance(min_samples_split, bool)
        or not isinstance(min_samples_split, (int, np.integer))
        or int(min_samples_split) < 2
    ):
        raise ValueError("min_samples_split must be an integer >= 2")
    if (
        isinstance(min_samples_leaf, bool)
        or not isinstance(min_samples_leaf, (int, np.integer))
        or int(min_samples_leaf) < 1
    ):
        raise ValueError("min_samples_leaf must be an integer >= 1")
    if random_state is not None and (
        isinstance(random_state, bool)
        or not isinstance(random_state, (int, np.integer))
    ):
        raise ValueError("random_state must be None or an integer")


class RandomForestClassifier(_StudentClassifierMixin):
    """Bootstrap-aggregated Random Forest classifier (Breiman, 2001).

    Combines ``n_estimators`` CART classification trees trained on bootstrap
    resamples with per-split random feature subsampling (``max_features``) to
    reduce inter-tree error correlation :math:`\\rho` and ensemble variance
    (CMOR 438 Chapter 16).

    Parameters
    ----------
    n_estimators
        Number of trees in the forest (``>= 1``).
    max_depth
        Optional positive maximum depth for each tree (``None`` for unpruned).
    min_samples_split
        Minimum samples required to attempt a node split (``>= 2``).
    min_samples_leaf
        Minimum samples required in each child leaf (``>= 1``).
    max_features
        Feature subset size per split (``"sqrt"``, ``"log2"``, ``"third"``,
        ``None``, ``int``, or ``float`` in ``(0.0, 1.0]``).
    oob_score
        Whether to compute out-of-bag generalization accuracy
        (``oob_score_``) and per-sample OOB class probabilities
        (``oob_decision_function_``) using unsampled bootstrap observations.
    random_state
        Optional integer seed controlling bootstrap sampling and feature subsets.

    Attributes
    ----------
    estimators_ : list[_RFClassificationTree]
        Fitted base trees in the ensemble.
    classes_ : numpy.ndarray of shape (n_classes_,)
        Sorted unique class labels observed during :meth:`fit`.
    n_classes_ : int
        Number of distinct classes observed during :meth:`fit`.
    feature_importances_ : numpy.ndarray of shape (n_features_in_,)
        Mean normalized impurity-decrease feature importances across trees.
    oob_score_ : float
        Out-of-bag classification accuracy (present only when
        ``oob_score=True``).
    oob_decision_function_ : numpy.ndarray of shape (n_samples, n_classes_)
        Out-of-bag predicted class probabilities, with ``NaN`` for samples never
        out-of-bag (present only when ``oob_score=True``).
    n_features_in_ : int
        Number of input features validated during :meth:`fit`.
    """

    def __init__(
        self,
        n_estimators: int = 50,
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_features: int | float | Literal["sqrt", "log2", "third"] | None = "sqrt",
        oob_score: bool = False,
        random_state: int | None = None,
    ) -> None:
        _validate_forest_params(
            n_estimators, max_depth, min_samples_split, min_samples_leaf, random_state
        )
        if isinstance(max_features, bool):
            raise ValueError("max_features cannot be a boolean")
        if not isinstance(oob_score, (bool, np.bool_)):
            raise ValueError("oob_score must be a boolean")
        self.n_estimators = int(n_estimators)
        self.max_depth = None if max_depth is None else int(max_depth)
        self.min_samples_split = int(min_samples_split)
        self.min_samples_leaf = int(min_samples_leaf)
        self.max_features = max_features
        self.oob_score = bool(oob_score)
        self.random_state = None if random_state is None else int(random_state)

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        """Fit ``n_estimators`` bootstrap classification trees."""
        _validate_forest_params(
            self.n_estimators,
            self.max_depth,
            self.min_samples_split,
            self.min_samples_leaf,
            self.random_state,
        )
        if not isinstance(self.oob_score, (bool, np.bool_)):
            raise ValueError("oob_score must be a boolean")
        array = self._validate_features(features)
        y_raw = np.asarray(targets)
        if y_raw.ndim != 1 or y_raw.shape[0] != array.shape[0]:
            raise ValueError("targets must contain one label per observation")
        if pd.isna(y_raw).any():
            raise ValueError("targets must not contain missing values")
        if np.issubdtype(y_raw.dtype, np.floating) and not np.isfinite(y_raw).all():
            raise ValueError("targets must not contain missing or non-finite values")

        classes, y_encoded = np.unique(y_raw, return_inverse=True)
        n_samples, n_features = array.shape
        n_classes = int(classes.shape[0])
        n_subfeatures = _resolve_max_features(self.max_features, n_features)
        rng = np.random.default_rng(self.random_state)

        estimators: list[_RFClassificationTree] = []
        importances = np.zeros(n_features, dtype=float)
        oob_proba_sum = np.zeros((n_samples, n_classes), dtype=float)
        oob_counts = np.zeros(n_samples, dtype=np.int64)

        for _ in range(self.n_estimators):
            boot_idx = rng.integers(0, n_samples, size=n_samples)
            tree_rng = np.random.default_rng(int(rng.integers(0, 2**31 - 1)))
            tree = _RFClassificationTree(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf,
                n_subfeatures=n_subfeatures,
                rng=tree_rng,
            ).fit(
                array[boot_idx],
                np.asarray(y_encoded[boot_idx], dtype=np.int64),
                n_classes,
            )
            estimators.append(tree)
            importances += tree.feature_importances_
            if self.oob_score:
                oob_mask = np.ones(n_samples, dtype=bool)
                oob_mask[boot_idx] = False
                if np.any(oob_mask):
                    oob_proba_sum[oob_mask] += tree.predict_proba(array[oob_mask])
                    oob_counts[oob_mask] += 1

        self.estimators_ = estimators
        self.classes_ = classes
        self.n_classes_ = n_classes
        self.n_features_in_ = int(n_features)
        self.feature_importances_ = importances / self.n_estimators
        if self.oob_score:
            oob_df = np.full((n_samples, n_classes), np.nan, dtype=float)
            valid = oob_counts > 0
            oob_df[valid] = oob_proba_sum[valid] / oob_counts[valid, None]
            self.oob_decision_function_ = oob_df
            self.oob_score_ = (
                float(np.mean(np.argmax(oob_df[valid], axis=1) == y_encoded[valid]))
                if np.any(valid)
                else 0.0
            )
        else:
            for attr in ("oob_score_", "oob_decision_function_"):
                if hasattr(self, attr):
                    delattr(self, attr)
        return self

    def predict_proba(self, features: ArrayLike) -> NDArray[np.float64]:
        """Average predicted class probabilities across all trees."""
        if not hasattr(self, "estimators_"):
            raise RuntimeError("fit must be called before predict")
        array = self._validate_features(features)
        if array.shape[1] != self.n_features_in_:
            raise ValueError("features have the wrong shape for this fitted model")
        total = np.zeros((array.shape[0], self.n_classes_), dtype=float)
        for tree in self.estimators_:
            total += tree.predict_proba(array)
        return total / len(self.estimators_)

    def predict(self, features: ArrayLike) -> NDArray[np.generic]:
        """Predict class labels from ensemble-averaged probabilities."""
        proba = self.predict_proba(features)
        return np.asarray(self.classes_[np.argmax(proba, axis=1)])


class RandomForestRegressor(_StudentRegressorMixin):
    """Bootstrap-aggregated Random Forest regressor using CART regression trees.

    Parameters
    ----------
    n_estimators
        Number of regression trees in the forest (``>= 1``).
    max_depth
        Optional positive maximum tree depth.
    min_samples_split
        Minimum samples required to attempt a split (``>= 2``).
    min_samples_leaf
        Minimum samples required in each child leaf (``>= 1``).
    max_features
        Feature subset size per split (default ``"third"``).
    oob_score
        Whether to compute out-of-bag :math:`R^2` (``oob_score_``) and
        per-sample OOB predictions (``oob_prediction_``) from unsampled
        bootstrap observations.
    random_state
        Optional integer seed controlling bootstrap sampling and feature subsets.

    Attributes
    ----------
    estimators_ : list[DecisionTreeRegressor]
        Fitted base regression trees.
    feature_importances_ : numpy.ndarray of shape (n_features_in_,)
        Mean normalized variance-reduction feature importances across trees.
    oob_score_ : float
        Out-of-bag :math:`R^2` score (present only when ``oob_score=True``).
    oob_prediction_ : numpy.ndarray of shape (n_samples,)
        Out-of-bag continuous predictions, with ``NaN`` for samples never
        out-of-bag (present only when ``oob_score=True``).
    n_features_in_ : int
        Number of input features validated during :meth:`fit`.
    """

    def __init__(
        self,
        n_estimators: int = 50,
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_features: int | float | Literal["sqrt", "log2", "third"] | None = "third",
        oob_score: bool = False,
        random_state: int | None = None,
    ) -> None:
        _validate_forest_params(
            n_estimators, max_depth, min_samples_split, min_samples_leaf, random_state
        )
        if isinstance(max_features, bool):
            raise ValueError("max_features cannot be a boolean")
        if not isinstance(oob_score, (bool, np.bool_)):
            raise ValueError("oob_score must be a boolean")
        self.n_estimators = int(n_estimators)
        self.max_depth = None if max_depth is None else int(max_depth)
        self.min_samples_split = int(min_samples_split)
        self.min_samples_leaf = int(min_samples_leaf)
        self.max_features = max_features
        self.oob_score = bool(oob_score)
        self.random_state = None if random_state is None else int(random_state)

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        """Fit ``n_estimators`` bootstrap regression trees."""
        _validate_forest_params(
            self.n_estimators,
            self.max_depth,
            self.min_samples_split,
            self.min_samples_leaf,
            self.random_state,
        )
        if not isinstance(self.oob_score, (bool, np.bool_)):
            raise ValueError("oob_score must be a boolean")
        array = self._validate_features(features)
        y = np.asarray(targets, dtype=float)
        if y.ndim != 1 or y.shape[0] != array.shape[0]:
            raise ValueError("targets must contain one value per observation")
        if not np.isfinite(y).all():
            raise ValueError("targets must contain only finite values")

        n_samples, n_features = array.shape
        _resolve_max_features(self.max_features, n_features)
        rng = np.random.default_rng(self.random_state)

        estimators: list[DecisionTreeRegressor] = []
        importances = np.zeros(n_features, dtype=float)
        oob_pred_sum = np.zeros(n_samples, dtype=float)
        oob_counts = np.zeros(n_samples, dtype=np.int64)

        for _ in range(self.n_estimators):
            boot_idx = rng.integers(0, n_samples, size=n_samples)
            tree_seed = int(rng.integers(0, 2**31 - 1))
            tree = DecisionTreeRegressor(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf,
                max_features=self.max_features,
                random_state=tree_seed,
            ).fit(array[boot_idx], y[boot_idx])
            estimators.append(tree)
            importances += tree.feature_importances_
            if self.oob_score:
                oob_mask = np.ones(n_samples, dtype=bool)
                oob_mask[boot_idx] = False
                if np.any(oob_mask):
                    oob_pred_sum[oob_mask] += tree.predict(array[oob_mask])
                    oob_counts[oob_mask] += 1

        self.estimators_ = estimators
        self.n_features_in_ = int(n_features)
        self.feature_importances_ = importances / self.n_estimators
        if self.oob_score:
            oob_pred = np.full(n_samples, np.nan, dtype=float)
            valid = oob_counts > 0
            oob_pred[valid] = oob_pred_sum[valid] / oob_counts[valid]
            self.oob_prediction_ = oob_pred
            if np.any(valid):
                ss_res = float(np.sum((y[valid] - oob_pred[valid]) ** 2))
                ss_tot = float(np.sum((y[valid] - np.mean(y[valid])) ** 2))
                self.oob_score_ = (
                    (1.0 - ss_res / ss_tot)
                    if ss_tot > 0.0
                    else (1.0 if ss_res == 0.0 else 0.0)
                )
            else:
                self.oob_score_ = 0.0
        else:
            for attr in ("oob_score_", "oob_prediction_"):
                if hasattr(self, attr):
                    delattr(self, attr)
        return self

    def predict(self, features: ArrayLike) -> NDArray[np.float64]:
        """Average predicted targets across all fitted regression trees."""
        if not hasattr(self, "estimators_"):
            raise RuntimeError("fit must be called before predict")
        array = self._validate_features(features)
        if array.shape[1] != self.n_features_in_:
            raise ValueError("features have the wrong shape for this fitted model")
        preds = np.zeros(array.shape[0], dtype=float)
        for tree in self.estimators_:
            preds += tree.predict(array)
        return preds / len(self.estimators_)


def _validate_boosting_params(
    n_estimators: int,
    learning_rate: float,
    max_depth: int,
    min_samples_split: int,
    min_samples_leaf: int,
    subsample: float,
    random_state: int | None,
) -> None:
    _validate_forest_params(
        n_estimators, max_depth, min_samples_split, min_samples_leaf, random_state
    )
    if max_depth is None:
        raise ValueError("max_depth must be a positive integer for gradient boosting")
    if (
        isinstance(learning_rate, bool)
        or not isinstance(learning_rate, (int, float, np.number))
        or not np.isfinite(float(learning_rate))
        or float(learning_rate) <= 0.0
    ):
        raise ValueError("learning_rate must be finite and > 0.0")
    if (
        isinstance(subsample, bool)
        or not isinstance(subsample, (int, float, np.number))
        or not np.isfinite(float(subsample))
        or float(subsample) <= 0.0
        or float(subsample) > 1.0
    ):
        raise ValueError("subsample must be finite and in (0.0, 1.0]")


class GradientBoostingRegressor(_StudentRegressorMixin):
    """Stagewise additive Gradient Boosting regressor for squared error loss.

    Fits :math:`F_M(x) = \\bar{y} + \\nu \\sum_{m=1}^{M} h_m(x)` where each
    shallow regression tree :math:`h_m` approximates the negative MSE gradient
    (residual :math:`y - F_{m-1}(x)`) per CMOR 438 Chapter 16.

    Parameters
    ----------
    n_estimators
        Number of boosting stages (``>= 1``).
    learning_rate
        Shrinkage factor :math:`\\nu > 0` scaling each tree's contribution.
    max_depth
        Maximum depth of each weak-learner regression tree (``>= 1``).
    min_samples_split
        Minimum samples required to split an internal node (``>= 2``).
    min_samples_leaf
        Minimum samples required in each leaf (``>= 1``).
    subsample
        Fraction of training rows sampled without replacement per stage
        (``(0.0, 1.0]``).
    random_state
        Optional integer seed for stochastic subsampling.

    Attributes
    ----------
    init_prediction_ : float
        Initial constant prediction (training mean :math:`\\bar{y}`).
    estimators_ : list[DecisionTreeRegressor]
        Sequence of fitted residual regression trees.
    train_loss_ : list[float]
        Training MSE after each boosting stage.
    n_features_in_ : int
        Number of input features validated during :meth:`fit`.
    """

    def __init__(
        self,
        n_estimators: int = 50,
        learning_rate: float = 0.1,
        max_depth: int = 3,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        subsample: float = 1.0,
        random_state: int | None = None,
    ) -> None:
        _validate_boosting_params(
            n_estimators,
            learning_rate,
            max_depth,
            min_samples_split,
            min_samples_leaf,
            subsample,
            random_state,
        )
        self.n_estimators = int(n_estimators)
        self.learning_rate = float(learning_rate)
        self.max_depth = int(max_depth)
        self.min_samples_split = int(min_samples_split)
        self.min_samples_leaf = int(min_samples_leaf)
        self.subsample = float(subsample)
        self.random_state = None if random_state is None else int(random_state)

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        """Fit stagewise residual regression trees."""
        _validate_boosting_params(
            self.n_estimators,
            self.learning_rate,
            self.max_depth,
            self.min_samples_split,
            self.min_samples_leaf,
            self.subsample,
            self.random_state,
        )
        array = self._validate_features(features)
        y = np.asarray(targets, dtype=float)
        if y.ndim != 1 or y.shape[0] != array.shape[0]:
            raise ValueError("targets must contain one value per observation")
        if not np.isfinite(y).all():
            raise ValueError("targets must contain only finite values")

        n_samples, n_features = array.shape
        rng = np.random.default_rng(self.random_state)
        init_pred = float(np.mean(y))
        f_pred = np.full(n_samples, init_pred, dtype=float)

        estimators: list[DecisionTreeRegressor] = []
        train_loss: list[float] = []
        sub_size = max(1, int(round(self.subsample * n_samples)))

        for _ in range(self.n_estimators):
            residuals = y - f_pred
            if self.subsample < 1.0:
                idx = rng.choice(n_samples, size=sub_size, replace=False)
                x_stage, r_stage = array[idx], residuals[idx]
            else:
                x_stage, r_stage = array, residuals

            tree = DecisionTreeRegressor(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf,
                random_state=int(rng.integers(0, 2**31 - 1)),
            ).fit(x_stage, r_stage)
            f_pred = f_pred + self.learning_rate * tree.predict(array)
            estimators.append(tree)
            train_loss.append(float(np.mean((y - f_pred) ** 2)))

        self.init_prediction_ = init_pred
        self.estimators_ = estimators
        self.train_loss_ = train_loss
        self.n_features_in_ = int(n_features)
        return self

    def staged_predict(self, features: ArrayLike) -> list[NDArray[np.float64]]:
        """Return cumulative predictions after each boosting stage."""
        if not hasattr(self, "estimators_"):
            raise RuntimeError("fit must be called before staged_predict")
        array = self._validate_features(features)
        if array.shape[1] != self.n_features_in_:
            raise ValueError("features have the wrong shape for this fitted model")
        preds = np.full(array.shape[0], self.init_prediction_, dtype=float)
        stages: list[NDArray[np.float64]] = []
        for tree in self.estimators_:
            preds = preds + self.learning_rate * tree.predict(array)
            stages.append(preds.copy())
        return stages

    def predict(self, features: ArrayLike) -> NDArray[np.float64]:
        """Predict continuous targets from the additive tree expansion."""
        if not hasattr(self, "estimators_"):
            raise RuntimeError("fit must be called before predict")
        array = self._validate_features(features)
        if array.shape[1] != self.n_features_in_:
            raise ValueError("features have the wrong shape for this fitted model")
        preds = np.full(array.shape[0], self.init_prediction_, dtype=float)
        for tree in self.estimators_:
            preds = preds + self.learning_rate * tree.predict(array)
        return preds


def _sigmoid(logits: NDArray[np.float64]) -> NDArray[np.float64]:
    """Numerically stable logistic sigmoid."""
    clipped = np.clip(logits, -500.0, 500.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def _update_leaf_newton_values(
    node: _TreeNode,
    features: NDArray[np.float64],
    residuals: NDArray[np.float64],
    probs: NDArray[np.float64],
) -> _TreeNode:
    """Replace regression leaf means with Newton-Raphson log-odds steps."""
    if node.is_leaf:
        denom = float(np.sum(probs * (1.0 - probs)))
        gamma = float(np.sum(residuals)) / denom if denom > 1e-12 else 0.0
        return _TreeNode(
            value=np.array([gamma], dtype=float),
            impurity=node.impurity,
            n_samples=node.n_samples,
        )
    assert node.feature_index is not None and node.threshold is not None
    assert node.left is not None and node.right is not None
    left_mask = features[:, node.feature_index] <= node.threshold
    right_mask = ~left_mask
    return _TreeNode(
        value=node.value,
        impurity=node.impurity,
        n_samples=node.n_samples,
        feature_index=node.feature_index,
        threshold=node.threshold,
        left=_update_leaf_newton_values(
            node.left, features[left_mask], residuals[left_mask], probs[left_mask]
        ),
        right=_update_leaf_newton_values(
            node.right, features[right_mask], residuals[right_mask], probs[right_mask]
        ),
    )


class GradientBoostingClassifier(_StudentClassifierMixin):
    """Binary Gradient Boosting classifier minimizing logistic log-loss.

    Fits an additive log-odds expansion
    :math:`F_M(x) = \\text{logit}(\\bar{y}) + \\nu \\sum_{m=1}^{M} h_m(x)`
    using negative log-loss gradients :math:`y_i - \\sigma(F_{m-1}(x_i))` and
    Friedman (2001) Newton-Raphson leaf updates (CMOR 438 Chapter 16).

    Parameters
    ----------
    n_estimators
        Number of boosting stages (``>= 1``).
    learning_rate
        Shrinkage factor :math:`\\nu > 0`.
    max_depth
        Maximum depth of each weak-learner tree (``>= 1``).
    min_samples_split
        Minimum samples required to split an internal node (``>= 2``).
    min_samples_leaf
        Minimum samples required in each leaf (``>= 1``).
    subsample
        Fraction of training rows sampled per stage (``(0.0, 1.0]``).
    random_state
        Optional integer seed for stochastic subsampling.

    Attributes
    ----------
    init_logit_ : float
        Initial constant log-odds prediction.
    estimators_ : list[DecisionTreeRegressor]
        Sequence of fitted Newton-updated regression trees.
    classes_ : numpy.ndarray of shape (2,)
        Sorted binary class labels observed during :meth:`fit`.
    train_loss_ : list[float]
        Training binary log-loss after each boosting stage.
    n_features_in_ : int
        Number of input features validated during :meth:`fit`.
    """

    def __init__(
        self,
        n_estimators: int = 50,
        learning_rate: float = 0.1,
        max_depth: int = 3,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        subsample: float = 1.0,
        random_state: int | None = None,
    ) -> None:
        _validate_boosting_params(
            n_estimators,
            learning_rate,
            max_depth,
            min_samples_split,
            min_samples_leaf,
            subsample,
            random_state,
        )
        self.n_estimators = int(n_estimators)
        self.learning_rate = float(learning_rate)
        self.max_depth = int(max_depth)
        self.min_samples_split = int(min_samples_split)
        self.min_samples_leaf = int(min_samples_leaf)
        self.subsample = float(subsample)
        self.random_state = None if random_state is None else int(random_state)

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        """Fit binary stagewise log-loss boosting trees."""
        _validate_boosting_params(
            self.n_estimators,
            self.learning_rate,
            self.max_depth,
            self.min_samples_split,
            self.min_samples_leaf,
            self.subsample,
            self.random_state,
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
        if classes.shape[0] != 2:
            raise ValueError("GradientBoostingClassifier requires exactly two classes")

        y_bin = y_encoded.astype(float)
        n_samples, n_features = array.shape
        rng = np.random.default_rng(self.random_state)

        p0 = float(np.clip(np.mean(y_bin), 1e-12, 1.0 - 1e-12))
        init_logit = float(np.log(p0 / (1.0 - p0)))
        f_logits = np.full(n_samples, init_logit, dtype=float)

        estimators: list[DecisionTreeRegressor] = []
        train_loss: list[float] = []
        sub_size = max(1, int(round(self.subsample * n_samples)))

        for _ in range(self.n_estimators):
            probs = _sigmoid(f_logits)
            residuals = y_bin - probs
            if self.subsample < 1.0:
                idx = rng.choice(n_samples, size=sub_size, replace=False)
                x_stage, r_stage, p_stage = array[idx], residuals[idx], probs[idx]
            else:
                x_stage, r_stage, p_stage = array, residuals, probs

            tree = DecisionTreeRegressor(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf,
                random_state=int(rng.integers(0, 2**31 - 1)),
            ).fit(x_stage, r_stage)
            tree.tree_ = _update_leaf_newton_values(
                tree.tree_, x_stage, r_stage, p_stage
            )
            f_logits = f_logits + self.learning_rate * tree.predict(array)
            estimators.append(tree)

            p_next = np.clip(_sigmoid(f_logits), 1e-12, 1.0 - 1e-12)
            loss = -float(
                np.mean(y_bin * np.log(p_next) + (1.0 - y_bin) * np.log(1.0 - p_next))
            )
            train_loss.append(loss)

        self.init_logit_ = init_logit
        self.estimators_ = estimators
        self.classes_ = classes
        self.n_classes_ = 2
        self.train_loss_ = train_loss
        self.n_features_in_ = int(n_features)
        return self

    def staged_predict_proba(self, features: ArrayLike) -> list[NDArray[np.float64]]:
        """Return cumulative class probabilities after each boosting stage."""
        if not hasattr(self, "estimators_"):
            raise RuntimeError("fit must be called before staged_predict_proba")
        array = self._validate_features(features)
        if array.shape[1] != self.n_features_in_:
            raise ValueError("features have the wrong shape for this fitted model")
        logits = np.full(array.shape[0], self.init_logit_, dtype=float)
        stages: list[NDArray[np.float64]] = []
        for tree in self.estimators_:
            logits = logits + self.learning_rate * tree.predict(array)
            pos_prob = _sigmoid(logits)
            stages.append(np.column_stack([1.0 - pos_prob, pos_prob]))
        return stages

    def staged_predict(self, features: ArrayLike) -> list[NDArray[np.generic]]:
        """Return cumulative predicted class labels after each boosting stage."""
        return [
            np.asarray(self.classes_[(proba[:, 1] >= 0.5).astype(int)])
            for proba in self.staged_predict_proba(features)
        ]

    def predict_proba(self, features: ArrayLike) -> NDArray[np.float64]:
        """Predict binary class probabilities from the additive log-odds model."""
        if not hasattr(self, "estimators_"):
            raise RuntimeError("fit must be called before predict")
        array = self._validate_features(features)
        if array.shape[1] != self.n_features_in_:
            raise ValueError("features have the wrong shape for this fitted model")
        logits = np.full(array.shape[0], self.init_logit_, dtype=float)
        for tree in self.estimators_:
            logits = logits + self.learning_rate * tree.predict(array)
        pos_prob = _sigmoid(logits)
        return np.column_stack([1.0 - pos_prob, pos_prob])

    def predict(self, features: ArrayLike) -> NDArray[np.generic]:
        """Predict binary class labels at the 0.5 probability threshold."""
        proba = self.predict_proba(features)
        return np.asarray(self.classes_[(proba[:, 1] >= 0.5).astype(int)])
