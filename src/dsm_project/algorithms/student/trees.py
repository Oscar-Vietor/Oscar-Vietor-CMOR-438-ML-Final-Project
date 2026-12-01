"""CART classification tree estimator using axis-aligned impurity reduction.

This module provides :class:`DecisionTreeClassifier`, the project's
student-authored interpretable recursive-partitioning classifier for the
``Decision trees (Primary interpretable)`` row of ``docs/PRODUCT_CONTRACT.md``
(supporting multi-class and binary classification tasks without target leakage
when evaluated inside grouped or temporal splits).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Self

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, ClassifierMixin


@dataclass(frozen=True)
class _TreeNode:
    """Immutable binary CART tree node representing either a split or a leaf."""

    value: NDArray[np.float64]
    impurity: float
    n_samples: int
    feature_index: int | None = None
    threshold: float | None = None
    left: _TreeNode | None = None
    right: _TreeNode | None = None

    @property
    def is_leaf(self) -> bool:
        """Return ``True`` when this node has no child subtrees."""
        return self.feature_index is None


def _node_impurity(
    counts: NDArray[np.float64],
    total: float,
    criterion: Literal["gini", "entropy"],
) -> float:
    """Compute Gini impurity or base-2 Shannon entropy for one count vector."""
    if total <= 0.0:
        return 0.0
    probs = counts / total
    if criterion == "gini":
        return float(1.0 - np.sum(probs * probs))
    nonzero = probs > 0.0
    return float(-np.sum(probs[nonzero] * np.log2(probs[nonzero])))


def _vectorized_impurity(
    counts: NDArray[np.float64],
    totals: NDArray[np.float64],
    criterion: Literal["gini", "entropy"],
) -> NDArray[np.float64]:
    """Compute node impurity across candidate split rows ``(n_splits, n_classes)``."""
    probs = counts / totals[:, None]
    if criterion == "gini":
        return 1.0 - np.sum(probs * probs, axis=1)
    safe_probs = np.where(probs > 0.0, probs, 1.0)
    terms = np.where(probs > 0.0, probs * np.log2(safe_probs), 0.0)
    return -np.sum(terms, axis=1)


class DecisionTreeClassifier(ClassifierMixin, BaseEstimator):
    """Fit a deterministic CART decision-tree classifier via impurity reduction.

    Recursively partitions the feature space :math:`X \\in \\mathbb{R}^{n \\times p}`
    using axis-aligned threshold tests :math:`x_j \\le t` that maximize weighted
    child impurity reduction:

    .. math::

        \\Delta I(j, t) = \\frac{n_{\\text{node}}}{N}
        \\left( I(\\text{node})
        - \\frac{n_L}{n_{\\text{node}}} I(\\text{left})
        - \\frac{n_R}{n_{\\text{node}}} I(\\text{right}) \\right)

    where :math:`I(\\cdot)` is either Gini impurity
    :math:`1 - \\sum_k p_k^2` or base-2 Shannon entropy
    :math:`-\\sum_{p_k > 0} p_k \\log_2 p_k`, and leaf nodes predict normalized
    training class frequencies :math:`\\hat{p}_k = n_k / n_{\\text{leaf}}`.

    Parameters
    ----------
    criterion
        Impurity measure (``"gini"`` or ``"entropy"``).
    max_depth
        Optional positive maximum tree depth (``None`` allows unlimited depth
        until another stopping rule triggers; default ``4`` aligns with
        ``docs/PRODUCT_CONTRACT.md`` to limit variance on aggregate counts).
    min_samples_split
        Minimum number of samples required at a node before attempting a split
        (``>= 2``).
    min_samples_leaf
        Minimum number of samples required in both left and right child leaves
        (``>= 1``).
    min_impurity_decrease
        Nonnegative minimum sample-weighted impurity decrease required to
        accept a split.

    Attributes
    ----------
    classes_ : numpy.ndarray of shape (n_classes_,)
        Sorted unique class labels learned during :meth:`fit`.
    n_classes_ : int
        Number of distinct classes observed during :meth:`fit`.
    n_features_in_ : int
        Number of input features validated during :meth:`fit`.
    n_samples_fit_ : int
        Number of training rows observed during :meth:`fit`.
    tree_ : _TreeNode
        Fitted root node of the binary decision tree.
    feature_importances_ : numpy.ndarray of shape (n_features_in_,)
        Normalized total weighted impurity decrease contributed by each feature.
    max_depth_ : int
        Actual fitted depth of ``tree_`` (``0`` for a single root leaf).
    n_leaves_ : int
        Total number of terminal leaves in ``tree_``.

    Notes
    -----
    Assumptions and product fit:

    - Features are finite real-valued arrays; invariant to strictly monotone
      feature scaling (no ``StandardScaler`` required).
    - Fits the ``Decision trees (Primary interpretable)`` row of
      ``docs/PRODUCT_CONTRACT.md`` so interaction rules (for example chamber
      sector by prior-schooling shares) can be inspected without leaking
      grouped (``occupation_name``) or temporal holdout observations.
    - Failure conditions: raises ``ValueError`` on invalid hyperparameters,
      empty/non-2D/non-finite inputs, target length mismatches, or missing
      target values; raises ``RuntimeError`` if inference or inspection methods
      are called before :meth:`fit`.
    """

    def __init__(
        self,
        *,
        criterion: Literal["gini", "entropy"] = "gini",
        max_depth: int | None = 4,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        min_impurity_decrease: float = 0.0,
    ) -> None:
        self._validate_hyperparameters(
            criterion=criterion,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            min_impurity_decrease=min_impurity_decrease,
        )
        self.criterion: Literal["gini", "entropy"] = criterion
        self.max_depth = None if max_depth is None else int(max_depth)
        self.min_samples_split = int(min_samples_split)
        self.min_samples_leaf = int(min_samples_leaf)
        self.min_impurity_decrease = float(min_impurity_decrease)

    @staticmethod
    def _validate_hyperparameters(
        *,
        criterion: object,
        max_depth: object,
        min_samples_split: object,
        min_samples_leaf: object,
        min_impurity_decrease: object,
    ) -> None:
        """Validate tree splitting and regularization hyperparameters."""
        if criterion not in ("gini", "entropy"):
            raise ValueError("criterion must be 'gini' or 'entropy'")
        if max_depth is not None:
            if isinstance(max_depth, bool) or not isinstance(
                max_depth, (int, np.integer)
            ):
                raise ValueError("max_depth must be a positive integer or None")
            if int(max_depth) <= 0:
                raise ValueError("max_depth must be positive when provided")
        if isinstance(min_samples_split, bool) or not isinstance(
            min_samples_split, (int, np.integer)
        ):
            raise ValueError("min_samples_split must be an integer >= 2")
        if int(min_samples_split) < 2:
            raise ValueError("min_samples_split must be at least 2")
        if isinstance(min_samples_leaf, bool) or not isinstance(
            min_samples_leaf, (int, np.integer)
        ):
            raise ValueError("min_samples_leaf must be an integer >= 1")
        if int(min_samples_leaf) < 1:
            raise ValueError("min_samples_leaf must be at least 1")
        if isinstance(min_impurity_decrease, bool) or not isinstance(
            min_impurity_decrease, (int, float, np.number)
        ):
            raise ValueError("min_impurity_decrease must be a finite nonnegative float")
        dec = float(min_impurity_decrease)
        if not np.isfinite(dec) or dec < 0.0:
            raise ValueError("min_impurity_decrease must be finite and nonnegative")

    @staticmethod
    def _validate_features(features: ArrayLike) -> NDArray[np.float64]:
        """Validate and coerce ``features`` into a finite 2D float64 array."""
        array = np.asarray(features, dtype=float)
        if array.ndim != 2 or array.shape[0] == 0 or array.shape[1] == 0:
            raise ValueError("features must be a nonempty two-dimensional array")
        if not np.isfinite(array).all():
            raise ValueError("features must contain only finite values")
        return array

    def _best_split(
        self,
        features: NDArray[np.float64],
        y_encoded: NDArray[np.int64],
        parent_impurity: float,
        total_samples: int,
        n_classes: int,
    ) -> tuple[int, float, float] | None:
        """Find deterministic best ``(feature_idx, threshold, gain)`` or ``None``."""
        n_node, n_features = features.shape
        best_feature: int | None = None
        best_threshold = 0.0
        best_child_impurity = parent_impurity

        one_hot_eye = np.eye(n_classes, dtype=float)
        total_counts = np.bincount(y_encoded, minlength=n_classes).astype(float)
        n_left = np.arange(1, n_node, dtype=float)
        n_right = float(n_node) - n_left

        for feat_idx in range(n_features):
            col = features[:, feat_idx]
            order = np.argsort(col, kind="mergesort")
            col_sorted = col[order]
            if col_sorted[0] == col_sorted[-1]:
                continue

            valid = (
                (col_sorted[:-1] < col_sorted[1:])
                & (n_left >= self.min_samples_leaf)
                & (n_right >= self.min_samples_leaf)
            )
            if not np.any(valid):
                continue

            left_counts = np.cumsum(one_hot_eye[y_encoded[order]], axis=0)[:-1]
            right_counts = total_counts - left_counts

            left_valid = left_counts[valid]
            right_valid = right_counts[valid]
            n_left_v = n_left[valid]
            n_right_v = n_right[valid]

            left_imp = _vectorized_impurity(left_valid, n_left_v, self.criterion)
            right_imp = _vectorized_impurity(right_valid, n_right_v, self.criterion)
            weighted_child = (n_left_v * left_imp + n_right_v * right_imp) / float(
                n_node
            )

            best_pos = int(np.argmin(weighted_child))
            candidate_child = float(weighted_child[best_pos])
            if candidate_child + 1e-12 < best_child_impurity:
                valid_indices = np.flatnonzero(valid)
                split_idx = int(valid_indices[best_pos])
                best_child_impurity = candidate_child
                best_feature = feat_idx
                best_threshold = 0.5 * float(
                    col_sorted[split_idx] + col_sorted[split_idx + 1]
                )

        if best_feature is None:
            return None

        local_gain = parent_impurity - best_child_impurity
        weighted_gain = (float(n_node) / float(total_samples)) * local_gain
        if local_gain <= 1e-12 or weighted_gain < self.min_impurity_decrease:
            return None
        return best_feature, best_threshold, weighted_gain

    def _build_tree(
        self,
        features: NDArray[np.float64],
        y_encoded: NDArray[np.int64],
        *,
        depth: int,
        total_samples: int,
        n_classes: int,
        raw_importances: NDArray[np.float64],
    ) -> _TreeNode:
        """Recursively grow a binary CART classification tree."""
        n_node = features.shape[0]
        counts = np.bincount(y_encoded, minlength=n_classes).astype(float)
        probs = counts / float(n_node)
        impurity = _node_impurity(counts, float(n_node), self.criterion)

        depth_limit_reached = self.max_depth is not None and depth >= self.max_depth
        if (
            depth_limit_reached
            or n_node < self.min_samples_split
            or n_node < 2 * self.min_samples_leaf
            or impurity <= 0.0
        ):
            return _TreeNode(value=probs, impurity=impurity, n_samples=n_node)

        split = self._best_split(
            features,
            y_encoded,
            impurity,
            total_samples=total_samples,
            n_classes=n_classes,
        )
        if split is None:
            return _TreeNode(value=probs, impurity=impurity, n_samples=n_node)

        feat_idx, threshold, weighted_gain = split
        raw_importances[feat_idx] += weighted_gain
        left_mask = features[:, feat_idx] <= threshold
        left_node = self._build_tree(
            features[left_mask],
            y_encoded[left_mask],
            depth=depth + 1,
            total_samples=total_samples,
            n_classes=n_classes,
            raw_importances=raw_importances,
        )
        right_node = self._build_tree(
            features[~left_mask],
            y_encoded[~left_mask],
            depth=depth + 1,
            total_samples=total_samples,
            n_classes=n_classes,
            raw_importances=raw_importances,
        )
        return _TreeNode(
            value=probs,
            impurity=impurity,
            n_samples=n_node,
            feature_index=feat_idx,
            threshold=threshold,
            left=left_node,
            right=right_node,
        )

    @staticmethod
    def _tree_stats(node: _TreeNode) -> tuple[int, int]:
        """Return ``(max_depth, n_leaves)`` of a fitted tree."""
        if node.is_leaf or node.left is None or node.right is None:
            return 0, 1
        left_depth, left_leaves = DecisionTreeClassifier._tree_stats(node.left)
        right_depth, right_leaves = DecisionTreeClassifier._tree_stats(node.right)
        return 1 + max(left_depth, right_depth), left_leaves + right_leaves

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        """Fit the CART classification tree from training features and labels.

        Parameters
        ----------
        features
            Two-dimensional training matrix of shape ``(n_samples, n_features)``.
        targets
            One-dimensional class label array of shape ``(n_samples,)``.

        Returns
        -------
        DecisionTreeClassifier
            The fitted classifier instance.

        Raises
        ------
        ValueError
            If hyperparameters, shapes, finiteness, or target alignment fail.
        """
        self._validate_hyperparameters(
            criterion=self.criterion,
            max_depth=self.max_depth,
            min_samples_split=self.min_samples_split,
            min_samples_leaf=self.min_samples_leaf,
            min_impurity_decrease=self.min_impurity_decrease,
        )
        array = self._validate_features(features)
        target_array = np.asarray(targets)
        if target_array.shape != (array.shape[0],):
            raise ValueError("targets must contain one label per observation")
        if pd.isna(target_array).any():
            raise ValueError("targets may not contain missing values")

        classes, y_encoded = np.unique(target_array, return_inverse=True)
        n_samples, n_features = array.shape
        n_classes = len(classes)

        raw_importances = np.zeros(n_features, dtype=float)
        root = self._build_tree(
            array,
            np.asarray(y_encoded, dtype=np.int64),
            depth=0,
            total_samples=n_samples,
            n_classes=n_classes,
            raw_importances=raw_importances,
        )
        total_imp = float(raw_importances.sum())
        importances = (
            raw_importances / total_imp if total_imp > 0.0 else raw_importances
        )
        actual_depth, n_leaves = self._tree_stats(root)

        self.classes_ = classes
        self.n_classes_ = n_classes
        self.n_features_in_ = n_features
        self.n_samples_fit_ = n_samples
        self.tree_ = root
        self.feature_importances_ = np.asarray(importances, dtype=float)
        self.max_depth_ = actual_depth
        self.n_leaves_ = n_leaves
        return self

    def get_depth(self) -> int:
        """Return the fitted maximum depth of the decision tree."""
        if not hasattr(self, "tree_"):
            raise RuntimeError("fit must be called before get_depth")
        return int(self.max_depth_)

    def get_n_leaves(self) -> int:
        """Return the number of terminal leaf nodes in the fitted tree."""
        if not hasattr(self, "tree_"):
            raise RuntimeError("fit must be called before get_n_leaves")
        return int(self.n_leaves_)

    def _predict_row(self, row: NDArray[np.float64]) -> NDArray[np.float64]:
        """Traverse ``tree_`` for a single observation row."""
        node = self.tree_
        while not node.is_leaf:
            assert node.feature_index is not None and node.threshold is not None
            assert node.left is not None and node.right is not None
            if row[node.feature_index] <= node.threshold:
                node = node.left
            else:
                node = node.right
        return node.value

    def predict_proba(self, features: ArrayLike) -> NDArray[np.float64]:
        """Predict leaf class-frequency probabilities for each row.

        Parameters
        ----------
        features
            Two-dimensional matrix with ``n_features_in_`` columns.

        Returns
        -------
        numpy.ndarray of shape (n_samples, n_classes_)
            Row-stochastic class probability estimates in ``classes_`` order.

        Raises
        ------
        RuntimeError
            If called before :meth:`fit`.
        ValueError
            If ``features`` is empty, not 2D, non-finite, or mismatches
            ``n_features_in_``.
        """
        if not hasattr(self, "tree_"):
            raise RuntimeError("fit must be called before predict")
        array = self._validate_features(features)
        if array.shape[1] != self.n_features_in_:
            raise ValueError("features have the wrong shape for this fitted model")
        return np.vstack([self._predict_row(row) for row in array])

    def predict(self, features: ArrayLike) -> NDArray[np.generic]:
        """Predict class labels using modal leaf frequencies (lowest tie-break).

        Parameters
        ----------
        features
            Two-dimensional matrix with ``n_features_in_`` columns.

        Returns
        -------
        numpy.ndarray of shape (n_samples,)
            Predicted labels from ``classes_``.
        """
        proba = self.predict_proba(features)
        indices = np.argmax(proba, axis=1)
        return np.asarray(self.classes_[indices])
