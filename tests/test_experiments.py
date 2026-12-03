"""Integration tests for supervised and unsupervised experiment paths."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dsm_project.config import ProjectConfig, load_config
from dsm_project.contracts import (
    DatasetProvenance,
    ProjectDataset,
    TaskDefinition,
    TaskKind,
)
from dsm_project.data import load_project_dataset
from dsm_project.evaluation import comparison_table
from dsm_project.experiments import (
    available_models,
    evaluate_supervised_estimator,
    fit_supervised_candidate,
    run_clustering_example,
    run_pca_example,
)


def configured_example():
    config = load_config("configs/example.toml")
    return config, load_project_dataset(config)


def test_supervised_reference_paths_produce_finite_evidence() -> None:
    config, dataset = configured_example()
    regression = fit_supervised_candidate(
        dataset, config, task_name="regression", model_name="linear_regression"
    )
    classification = fit_supervised_candidate(
        dataset,
        config,
        task_name="classification",
        model_name="logistic_regression",
    )

    assert np.isfinite(regression.metric_value)
    assert 0.0 <= classification.metric_value <= 1.0
    assert regression.train_rows + regression.test_rows == len(dataset.observations)
    assert len(regression.observed) == regression.test_rows
    assert len(regression.predictions) == regression.test_rows
    assert len(regression.holdout_features) == regression.test_rows
    assert regression.model_name == "reference:linear_regression"


def test_student_and_reference_estimators_share_the_evaluation_boundary() -> None:
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from dsm_project.algorithms import create_student_algorithm

    config, dataset = configured_example()
    estimator = make_pipeline(
        StandardScaler(),
        create_student_algorithm("batch_linear_regression", learning_rate=0.05),
    )
    result = evaluate_supervised_estimator(
        dataset,
        config,
        task_name="regression",
        estimator_name="student:batch_linear_regression",
        estimator=estimator,
    )

    assert result.model_name == "student:batch_linear_regression"
    assert np.isfinite(result.metric_value)


def test_every_declared_classification_family_runs() -> None:
    config, dataset = configured_example()
    table = comparison_table(
        dataset,
        config,
        task_name="classification",
        model_names=available_models(TaskKind.CLASSIFICATION),
    )

    assert set(table["model"]) == {
        f"reference:{name}" for name in available_models(TaskKind.CLASSIFICATION)
    }
    assert table["value"].between(0.0, 1.0).all()


def test_unsupervised_paths_do_not_require_targets_for_fitting() -> None:
    config, dataset = configured_example()
    clustering = run_clustering_example(dataset, config)
    representation = run_pca_example(dataset)

    assert len(clustering.labels) == len(dataset.observations)
    assert -1.0 <= clustering.stability_ari <= 1.0
    assert representation.coordinates.shape == (len(dataset.observations), 2)
    assert representation.components.shape == (2, len(representation.feature_names))
    assert 0.0 < representation.explained_variance_ratio.sum() <= 1.0


def test_grouped_split_and_single_year_time_fallback(tmp_path: Path) -> None:
    """Enforce zero group overlap when group_column is configured."""
    rng = np.random.default_rng(438)
    groups = np.repeat(["OccA", "OccB", "OccC", "OccD", "OccE", "OccF"], 3)
    x1 = rng.normal(size=len(groups))
    x2 = rng.normal(size=len(groups))
    obs = pd.DataFrame(
        {
            "observation_id": [f"id_{i}" for i in range(len(groups))],
            "reporting_year": 2025,
            "occupation_name": groups,
            "x1": x1,
            "x2": x2,
            "target": 2.0 * x1 - x2 + 10.0,
        }
    )
    dataset = ProjectDataset(
        observations=obs,
        identifier="observation_id",
        tasks={
            "regression": TaskDefinition(
                name="grouped reg",
                kind=TaskKind.REGRESSION,
                feature_columns=("x1", "x2"),
                target_column="target",
                metric="root_mean_squared_error",
            )
        },
        provenance=DatasetProvenance("syn", "syn", "test", "row"),
    )
    config = ProjectConfig(
        path=tmp_path / "configs" / "student.toml",
        project={"name": "test"},
        dataset={"adapter": "csv"},
        tasks={},
        split={
            "random_state": 438,
            "test_fraction": 0.25,
            "group_column": "occupation_name",
            "time_column": "reporting_year",
        },
    )

    result = fit_supervised_candidate(
        dataset, config, task_name="regression", model_name="linear_regression"
    )
    test_groups = set(obs.loc[result.holdout_features.index, "occupation_name"])
    train_indices = obs.index.difference(result.holdout_features.index)
    train_groups = set(obs.loc[train_indices, "occupation_name"])
    assert train_groups
    assert test_groups
    assert train_groups.isdisjoint(test_groups)


def test_temporal_split_prevents_future_lookahead(tmp_path: Path) -> None:
    """Enforce chronological cutoff (max train time < min test time) on time series."""
    obs = pd.DataFrame(
        {
            "observation_id": [f"row_{i}" for i in range(12)],
            "year": [
                2020,
                2020,
                2020,
                2021,
                2021,
                2021,
                2022,
                2022,
                2022,
                2023,
                2023,
                2023,
            ],
            "x1": np.arange(12, dtype=float),
            "target": np.arange(12, dtype=float) * 3.0,
        }
    )
    dataset = ProjectDataset(
        observations=obs,
        identifier="observation_id",
        tasks={
            "regression": TaskDefinition(
                name="temporal reg",
                kind=TaskKind.REGRESSION,
                feature_columns=("x1",),
                target_column="target",
                metric="root_mean_squared_error",
            )
        },
        provenance=DatasetProvenance("syn", "syn", "test", "row"),
    )
    config = ProjectConfig(
        path=tmp_path / "configs" / "student.toml",
        project={"name": "test"},
        dataset={"adapter": "csv"},
        tasks={},
        split={
            "random_state": 438,
            "test_fraction": 0.25,
            "time_column": "year",
        },
    )
    result = fit_supervised_candidate(
        dataset, config, task_name="regression", model_name="linear_regression"
    )
    test_years = obs.loc[result.holdout_features.index, "year"]
    train_years = obs.loc[obs.index.difference(result.holdout_features.index), "year"]
    assert train_years.max() < test_years.min()

    bad_config = ProjectConfig(
        path=config.path,
        project=config.project,
        dataset=config.dataset,
        tasks={},
        split={"random_state": 438, "test_fraction": 0.25, "group_column": "missing"},
    )
    with pytest.raises(ValueError, match="Missing split group column"):
        fit_supervised_candidate(
            dataset, bad_config, task_name="regression", model_name="linear_regression"
        )


def test_quality_guards_reject_non_finite_single_class_and_total_rows(
    tmp_path: Path,
) -> None:
    """Verify supervised/unsupervised guards reject NaNs, single-class, totals."""
    obs = pd.DataFrame(
        {
            "observation_id": ["a", "b", "c", "d", "e", "f"],
            "grp": ["g1", "g1", "g2", "g2", "g3", "g3"],
            "is_total_row": [True, False, False, False, False, False],
            "x1": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "y_cls": [0, 0, 0, 0, 1, 1],
        }
    )
    ds = ProjectDataset(
        observations=obs,
        identifier="observation_id",
        tasks={
            "classification": TaskDefinition(
                name="cls",
                kind=TaskKind.CLASSIFICATION,
                feature_columns=("x1",),
                target_column="y_cls",
                metric="balanced_accuracy",
            ),
            "unsupervised": TaskDefinition(
                name="unsup",
                kind=TaskKind.UNSUPERVISED,
                feature_columns=("x1",),
                target_column=None,
                metric="silhouette",
            ),
        },
        provenance=DatasetProvenance("syn", "syn", "test", "row"),
    )
    cfg = ProjectConfig(
        path=tmp_path / "configs" / "student.toml",
        project={"name": "test"},
        dataset={"adapter": "csv"},
        tasks={},
        split={"random_state": 0, "test_fraction": 0.35, "group_column": "grp"},
    )

    with pytest.raises(ValueError, match="aggregate is_total_row rows"):
        run_clustering_example(ds, cfg, clusters=2)

    ds_leaf = ProjectDataset(
        observations=obs.assign(is_total_row=False),
        identifier=ds.identifier,
        tasks=ds.tasks,
        provenance=ds.provenance,
    )
    # Seed 0 places g3 (the only class-1 group) in holdout -> train has <2 classes.
    with pytest.raises(ValueError, match="<2 classes"):
        fit_supervised_candidate(
            ds_leaf, cfg, task_name="classification", model_name="logistic_regression"
        )

    obs_nan = obs.assign(is_total_row=False, x1=[1.0, np.nan, 3.0, 4.0, 5.0, 6.0])
    ds_nan = ProjectDataset(
        observations=obs_nan,
        identifier=ds.identifier,
        tasks=ds.tasks,
        provenance=ds.provenance,
    )
    with pytest.raises(ValueError, match="missing or non-finite values"):
        run_pca_example(ds_nan, components=1)
    with pytest.raises(ValueError, match="missing or non-finite values"):
        fit_supervised_candidate(
            ds_nan, cfg, task_name="classification", model_name="logistic_regression"
        )
