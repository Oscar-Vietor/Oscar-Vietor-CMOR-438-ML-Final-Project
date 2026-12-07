"""Versioned model-bundle persistence."""

from dsm_project.artifacts.bundle import ModelBundle, load_bundle, save_bundle
from dsm_project.artifacts.student_bundle import (
    STUDENT_ARTIFACT_SCHEMA_VERSION,
    StudentArtifactBundle,
    build_and_save_student_artifact,
    compute_reference_stats,
    load_artifact_bundle,
    predict_from_bundle,
    save_student_artifact_bundle,
)

__all__ = [
    "ModelBundle",
    "STUDENT_ARTIFACT_SCHEMA_VERSION",
    "StudentArtifactBundle",
    "build_and_save_student_artifact",
    "compute_reference_stats",
    "load_artifact_bundle",
    "load_bundle",
    "predict_from_bundle",
    "save_bundle",
    "save_student_artifact_bundle",
]
