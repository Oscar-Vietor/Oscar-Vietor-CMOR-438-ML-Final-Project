"""Leakage-resistant supervised reference experiments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import balanced_accuracy_score, root_mean_squared_error
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from dsm_project.config import ProjectConfig
from dsm_project.contracts import ProjectDataset, TaskKind


@dataclass(frozen=True)
class ExperimentResult:
    """Candidate model plus bounded held-out evidence.

    The holdout fields support diagnostics in executable reports without
    forcing notebooks to reproduce the package's split logic. They are not
    written into the promoted model artifact.
    """

    model_name: str
    task_name: str
    metric_name: str
    metric_value: float
    train_rows: int
    test_rows: int
    feature_names: tuple[str, ...]
    estimator: BaseEstimator
    holdout_features: pd.DataFrame
    observed: np.ndarray
    predictions: np.ndarray


def available_models(kind: TaskKind) -> tuple[str, ...]:
    """Return the stable reference model names for a supervised task kind.

    Parameters
    ----------
    kind
        Supervised task variant (:attr:`TaskKind.REGRESSION` or
        :attr:`TaskKind.CLASSIFICATION`).

    Returns
    -------
    tuple[str, ...]
        Ordered tuple of supported reference estimator identifiers.

    Raises
    ------
    ValueError
        If ``kind`` is not a supervised task kind.
    """

    catalogs = {
        TaskKind.REGRESSION: (
            "linear_regression",
            "neighbors",
            "kernel_svm",
            "decision_tree",
            "random_forest",
            "gradient_boosting",
            "neural_network",
        ),
        TaskKind.CLASSIFICATION: (
            "logistic_regression",
            "linear_svm",
            "kernel_svm",
            "neighbors",
            "decision_tree",
            "random_forest",
            "gradient_boosting",
            "neural_network",
        ),
    }
    if kind not in catalogs:
        raise ValueError(f"No supervised catalog exists for {kind}")
    return catalogs[kind]


def _candidate(model_name: str, kind: TaskKind, seed: int) -> BaseEstimator:
    if kind is TaskKind.REGRESSION:
        models: dict[str, BaseEstimator] = {
            "linear_regression": LinearRegression(),
            "neighbors": KNeighborsRegressor(n_neighbors=7),
            "kernel_svm": SVR(C=5.0),
            "decision_tree": DecisionTreeRegressor(max_depth=4, random_state=seed),
            "random_forest": RandomForestRegressor(
                n_estimators=100, random_state=seed, n_jobs=1
            ),
            "gradient_boosting": GradientBoostingRegressor(random_state=seed),
            "neural_network": MLPRegressor(
                hidden_layer_sizes=(24, 12),
                max_iter=3_000,
                random_state=seed,
            ),
        }
    elif kind is TaskKind.CLASSIFICATION:
        models = {
            "logistic_regression": LogisticRegression(max_iter=3_000),
            "linear_svm": SVC(kernel="linear", C=1.0),
            "kernel_svm": SVC(kernel="rbf", C=2.0),
            "neighbors": KNeighborsClassifier(n_neighbors=7),
            "decision_tree": DecisionTreeClassifier(max_depth=4, random_state=seed),
            "random_forest": RandomForestClassifier(
                n_estimators=100, random_state=seed, n_jobs=1
            ),
            "gradient_boosting": GradientBoostingClassifier(random_state=seed),
            "neural_network": MLPClassifier(
                hidden_layer_sizes=(24, 12),
                max_iter=3_000,
                random_state=seed,
            ),
        }
    else:
        raise ValueError("A supervised candidate requires a supervised task")
    try:
        estimator = models[model_name]
    except KeyError as error:
        raise ValueError(f"Unknown {kind.value} model: {model_name}") from error
    return make_pipeline(StandardScaler(), estimator)


def _split_indices(
    observations: pd.DataFrame,
    config: ProjectConfig,
    task_kind: TaskKind,
    targets: pd.Series,
) -> tuple[np.ndarray, np.ndarray]:
    """Partition row indices by ``time_column``, ``group_column``, or fallback.

    Parameters
    ----------
    observations
        Validated observation DataFrame containing configured split columns.
    config
        Loaded project configuration providing ``split["test_fraction"]``,
        ``split["random_state"]``, and optional ``time_column`` /
        ``group_column`` settings.
    task_kind
        Supervised task kind controlling stratification in fallback splits.
    targets
        Target series aligned row-for-row with ``observations``.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray]
        Disjoint positional index arrays ``(train_idx, test_idx)``. Chronological
        splits trigger when ``time_column`` has at least two distinct values;
        single-period frames fall through to grouped or stratified splits.

    Raises
    ------
    ValueError
        If declared ``time_column`` or ``group_column`` is absent, contains
        null values, or has fewer than two distinct groups.
    """

    test_fraction = float(config.split["test_fraction"])
    seed = int(config.split.get("random_state", 438))

    time_col = config.split.get("time_column")
    if time_col:
        time_col_name = str(time_col)
        if time_col_name not in observations:
            raise ValueError(f"Missing split time column: {time_col_name}")
        if observations[time_col_name].isna().any():
            raise ValueError(
                f"Split time column {time_col_name!r} contains missing values"
            )
        unique_times = np.sort(observations[time_col_name].unique())
        if len(unique_times) >= 2:
            n_rows = len(observations)
            best_cutoff = unique_times[0]
            best_diff = float("inf")
            for cutoff in unique_times[:-1]:
                test_rows = int((observations[time_col_name] > cutoff).sum())
                if test_rows == 0 or test_rows == n_rows:
                    continue
                diff = abs((test_rows / n_rows) - test_fraction)
                if diff < best_diff:
                    best_diff = diff
                    best_cutoff = cutoff
            train_mask = observations[time_col_name] <= best_cutoff
            return np.flatnonzero(train_mask), np.flatnonzero(~train_mask)

    group_col = config.split.get("group_column")
    if group_col:
        group_col_name = str(group_col)
        if group_col_name not in observations:
            raise ValueError(f"Missing split group column: {group_col_name}")
        if observations[group_col_name].isna().any():
            raise ValueError(
                f"Split group column {group_col_name!r} contains missing values"
            )
        if observations[group_col_name].nunique() < 2:
            raise ValueError(
                f"Split group column {group_col_name!r} requires at least two groups"
            )
        splitter = GroupShuffleSplit(
            n_splits=1,
            test_size=test_fraction,
            random_state=seed,
        )
        train_idx, test_idx = next(
            splitter.split(observations, groups=observations[group_col_name])
        )
        return np.asarray(train_idx, dtype=int), np.asarray(test_idx, dtype=int)

    indices = np.arange(len(observations))
    stratify: Any = targets if task_kind is TaskKind.CLASSIFICATION else None
    train_idx, test_idx = train_test_split(
        indices,
        test_size=test_fraction,
        random_state=seed,
        stratify=stratify,
    )
    return np.asarray(train_idx, dtype=int), np.asarray(test_idx, dtype=int)


def evaluate_supervised_estimator(
    dataset: ProjectDataset,
    config: ProjectConfig,
    *,
    task_name: str,
    estimator_name: str,
    estimator: BaseEstimator,
) -> ExperimentResult:
    """Fit and score an estimator on the configured train/holdout split.

    Student-owned estimators and trusted references share this same boundary so
    that partitioning, temporal/group isolation, and metrics stay consistent.

    Parameters
    ----------
    dataset
        Validated :class:`~dsm_project.contracts.ProjectDataset` containing
        features, targets, and task declarations.
    config
        Project configuration governing split strategy and random seed.
    task_name
        Name of the supervised task key in ``dataset.tasks``.
    estimator_name
        Display label recorded on the returned :class:`ExperimentResult`.
    estimator
        Unfitted scikit-learn-compatible estimator or pipeline.

    Returns
    -------
    ExperimentResult
        Fitted estimator, held-out metric (RMSE for regression, balanced
        accuracy for classification), and holdout predictions/observations.

    Raises
    ------
    ValueError
        If ``task_name`` is unknown or refers to an unsupervised task.
    RuntimeError
        If holdout evaluation produces a non-finite metric value.
    """

    try:
        task = dataset.tasks[task_name]
    except KeyError as error:
        raise ValueError(f"Unknown task: {task_name}") from error
    if task.kind is TaskKind.UNSUPERVISED or task.target_column is None:
        raise ValueError("Use an unsupervised runner for this task")

    features = dataset.observations.loc[:, task.feature_columns]
    targets = dataset.observations.loc[:, task.target_column]
    if not np.isfinite(features.to_numpy(dtype=float)).all():
        raise ValueError(
            f"Task {task_name!r} features contain missing or non-finite values"
        )
    if not np.isfinite(targets.to_numpy(dtype=float)).all():
        raise ValueError(
            f"Task {task_name!r} targets contain missing or non-finite values"
        )
    train_idx, test_idx = _split_indices(
        dataset.observations,
        config,
        task.kind,
        targets,
    )
    train_x = features.iloc[train_idx]
    test_x = features.iloc[test_idx]
    train_y = targets.iloc[train_idx]
    test_y = targets.iloc[test_idx]
    if (
        task.kind is TaskKind.CLASSIFICATION
        and pd.Series(train_y).nunique(dropna=True) < 2
    ):
        raise ValueError(
            f"Classification training split for {task_name!r} contains <2 classes"
        )
    estimator.fit(train_x, train_y)
    predictions = estimator.predict(test_x)
    if task.kind is TaskKind.REGRESSION:
        metric_name = "root_mean_squared_error"
        metric_value = float(root_mean_squared_error(test_y, predictions))
    else:
        metric_name = "balanced_accuracy"
        metric_value = float(balanced_accuracy_score(test_y, predictions))
    if not np.isfinite(metric_value):
        raise RuntimeError("Evaluation produced a non-finite metric")
    return ExperimentResult(
        model_name=estimator_name,
        task_name=task_name,
        metric_name=metric_name,
        metric_value=metric_value,
        train_rows=len(train_x),
        test_rows=len(test_x),
        feature_names=task.feature_columns,
        estimator=estimator,
        holdout_features=test_x.copy(),
        observed=np.asarray(test_y),
        predictions=np.asarray(predictions),
    )


def fit_supervised_candidate(
    dataset: ProjectDataset,
    config: ProjectConfig,
    *,
    task_name: str,
    model_name: str,
) -> ExperimentResult:
    """Construct, fit, and evaluate one standardized reference estimator.

    Parameters
    ----------
    dataset
        Validated :class:`~dsm_project.contracts.ProjectDataset`.
    config
        Project configuration governing split strategy and random seed.
    task_name
        Target supervised task key in ``dataset.tasks``.
    model_name
        Candidate key supported by :func:`available_models`.

    Returns
    -------
    ExperimentResult
        Evaluated candidate result tagged ``"reference:<model_name>"``.

    Raises
    ------
    ValueError
        If ``task_name`` or ``model_name`` is invalid for the task kind.
    """

    try:
        task = dataset.tasks[task_name]
    except KeyError as error:
        raise ValueError(f"Unknown task: {task_name}") from error
    seed = int(config.split.get("random_state", 438))
    estimator = _candidate(model_name, task.kind, seed)
    return evaluate_supervised_estimator(
        dataset,
        config,
        task_name=task_name,
        estimator_name=f"reference:{model_name}",
        estimator=estimator,
    )
