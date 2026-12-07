"""Reusable package for the final machine-learning product."""

from importlib.metadata import PackageNotFoundError, version

from dsm_project.config import ProjectConfig, load_config
from dsm_project.contracts import DatasetAdapter, ProjectDataset, TaskDefinition

__all__ = [
    "DatasetAdapter",
    "ProjectConfig",
    "ProjectDataset",
    "TaskDefinition",
    "load_config",
]

try:
    __version__ = version("dsm-final-project")
except PackageNotFoundError:  # pragma: no cover - editable/uninstalled fallback
    __version__ = "1.0.2"
