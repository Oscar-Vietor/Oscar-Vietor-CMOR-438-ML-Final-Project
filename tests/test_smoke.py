"""Starter smoke tests for the dsm_project package."""

from __future__ import annotations

import dsm_project
from dsm_project import (
    DatasetAdapter,
    ProjectConfig,
    ProjectDataset,
    TaskDefinition,
    load_config,
)
from dsm_project.algorithms.registry import (
    TEMPLATE_ALGORITHMS,
    registered_student_algorithms,
)
from dsm_project.data import load_project_dataset


def test_package_imports_and_metadata() -> None:
    """Verify core package exports and version metadata."""

    assert isinstance(dsm_project.__version__, str)
    assert dsm_project.__version__
    assert ProjectConfig is not None
    assert DatasetAdapter is not None
    assert ProjectDataset is not None
    assert TaskDefinition is not None


def test_smoke_config_dataset_and_registry() -> None:
    """Verify example config loading, dataset validation, and student registry."""

    config = load_config("configs/example.toml")
    dataset = load_project_dataset(config)

    assert not dataset.observations.empty
    assert "ridge_regression" in registered_student_algorithms()
    assert "batch_linear_regression" in TEMPLATE_ALGORITHMS
